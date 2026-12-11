from __future__ import annotations

import argparse
import contextlib
import io
import json
import hashlib
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .common import Candidate, TrainConfig, digest, file_hash, read_json, save_json
from .data import load_digit_records, load_prepared, prepare
from .plots import compare_runs, digit_contact_sheet, search_plots, training_plot
from .search import bayesian_search, genetic_search, random_search
from .training import Evaluator, evaluate_predictions, fit, predict, save_model, runtime_versions


class Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def configuration(path):
    return TrainConfig(**read_json(path)) if path else TrainConfig()


def make_evaluator(args):
    arrays, meta = load_prepared(args.data)
    return Evaluator(arrays, meta, configuration(args.config), args.out,
                     seed=args.training_seed, require_convergence=not getattr(args, "allow_capped", False))


def search_command(args):
    evaluator = make_evaluator(args)
    directory = Path(args.out) / f"{args.method}_seed{args.seed}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "result.json"
    identity = {"method": args.method, "search_seed": args.seed, "budget": args.budget,
                "evaluator_signature": evaluator.signature, "search_code": file_hash(Path(__file__).with_name("search.py")),
                "population": args.population, "offspring": args.offspring, "mutation": args.mutation,
                "initial_points": args.initial_points, "allow_capped": args.allow_capped}
    if path.exists():
        old = read_json(path)
        if old.get("run_identity") != identity:
            raise ValueError("Existing run has different settings. Use a new --out directory.")
        if old.get("complete"):
            print(json.dumps({"already_complete": str(path), "winner": old["winner"]}, indent=2))
            return

    def checkpoint(result):
        result.update(run_identity=identity, evaluator_signature=evaluator.signature,
                      evaluator_identity=evaluator.identity, exploratory=args.allow_capped,
                      objective_calls=evaluator.calls)
        save_json(path, result)
        if result["trials"]:
            last = result["trials"][-1]
            print(f"{args.method.upper()} evaluation {last['evaluation']}/{args.budget}: "
                  f"{last['candidate']} F1={last['fitness']:.5f}", flush=True)

    with open(directory / "progress.log", "a") as log, contextlib.redirect_stdout(Tee(sys.stdout, log)):
        if args.method == "ga":
            result = genetic_search(evaluator, args.budget, args.seed, args.population,
                                    args.offspring, args.mutation, callback=checkpoint)
        elif args.method == "bo":
            result = bayesian_search(evaluator, args.budget, args.seed,
                                     args.initial_points, callback=checkpoint)
        else:
            result = random_search(evaluator, args.budget, args.seed, callback=checkpoint)
    search_plots(result, directory / "figures")
    print(json.dumps({"result": str(path), "winner": result["winner"],
                      "validation_f1": result["winner_fitness"]}, indent=2))


def freeze_command(args):
    evaluator = make_evaluator(args)
    selections = {}
    sources = {}
    for source in args.results:
        result = read_json(source)
        if (not result.get("complete") or result.get("exploratory") or
                result.get("evaluator_signature") != evaluator.signature):
            raise ValueError("Freeze requires completed converged runs with this exact training protocol")
        method = result["method"]
        if method not in ("ga", "bo") or method in selections:
            raise ValueError("Provide exactly one GA and one BO result")
        selected = evaluator.evaluate(Candidate(**result["winner"]))
        selections[method] = {"candidate": result["winner"],
                              "validation_f1": selected["validation_f1"],
                              "fixed_epochs": selected["epochs"],
                              "epoch_rule": "same full-data passes as selected convergence run; fixed before test access"}
        sources[method] = {"path": str(Path(source)), "sha256": file_hash(source),
                           "search_seed": result["seed"], "budget": result["budget"]}
    if set(selections) != {"ga", "bo"}:
        raise ValueError("Both GA and BO selections are required")
    if len({s["budget"] for s in sources.values()}) != 1:
        raise ValueError("Final comparison requires matching GA and BO evaluation budgets")
    manifest = {"data_sha256": evaluator.metadata["prepared_sha256"],
                "config": asdict(evaluator.config), "evaluator_signature": evaluator.signature,
                "training_code_sha256": evaluator.identity["code"],
                "protocol_code_sha256": {name: file_hash(Path(__file__).with_name(name))
                                         for name in ("cli.py", "common.py", "data.py", "search.py", "training.py")},
                "runtime": runtime_versions(),
                "training_seed": args.training_seed, "final_seed": args.final_seed,
                "selections": selections, "sources": sources,
                "test_used_for_decisions": False}
    manifest["decision_hash"] = digest(manifest)
    output = Path(args.manifest)
    if output.exists():
        if read_json(output) != manifest:
            raise ValueError("Refusing to overwrite a different frozen decision manifest")
    else:
        save_json(output, manifest)
    print(f"Frozen decisions: {output}; no test data accessed")


def final_command(args):
    manifest = read_json(args.manifest)
    hashed = {k: v for k, v in manifest.items() if k != "decision_hash"}
    if digest(hashed) != manifest["decision_hash"]:
        raise ValueError("Decision manifest was edited after freezing")
    for name, expected in manifest.get("protocol_code_sha256", {}).items():
        if file_hash(Path(__file__).with_name(name)) != expected:
            raise ValueError(f"Protocol implementation changed after freezing: {name}")
    arrays, metadata = load_prepared(args.data)
    if metadata["prepared_sha256"] != manifest["data_sha256"]:
        raise ValueError("Frozen decisions belong to a different dataset")
    if file_hash(Path(__file__).with_name("training.py")) != manifest["training_code_sha256"]:
        raise ValueError("Training implementation changed after decisions were frozen")
    if runtime_versions() != manifest["runtime"]:
        raise ValueError("Numerical library versions changed after decisions were frozen")
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    ledger_path = output / "test_access.json"
    test_sha = file_hash(args.test)
    ledger = {"decision_hash": manifest["decision_hash"], "test_sha256": test_sha}
    # Write the access ledger BEFORE opening the test object array.
    if ledger_path.exists() and read_json(ledger_path) != ledger:
        raise ValueError("This output already contains a different final test evaluation")
    save_json(ledger_path, ledger)
    test_data = None
    test_matches = None
    for method, selection in manifest["selections"].items():
        path = output / f"{method}_final.json"
        if path.exists():
            previous = read_json(path)
            if previous.get("decision_hash") != manifest["decision_hash"]:
                raise ValueError("Existing final result belongs to different decisions")
            print(f"Already evaluated: {path}")
            continue
        candidate = Candidate(**selection["candidate"])
        model, result = fit(arrays["x"], arrays["y"], candidate,
                            TrainConfig(**manifest["config"]), manifest["final_seed"],
                            fixed_epochs=selection["fixed_epochs"])
        if test_data is None:
            test_data = load_digit_records(args.test)[0]
            training_hashes = {hashlib.sha256(row.tobytes()).digest() for row in arrays["x"]}
            test_matches = np.array([hashlib.sha256(row.tobytes()).digest() in training_hashes
                                     for row in test_data[0]], dtype=bool)
        test_x, test_y = test_data[:2]
        predictions = predict(model, test_x)
        result.update(method=method, candidate=candidate.to_dict(),
                      decision_hash=manifest["decision_hash"], test_examples=len(test_y),
                      test=evaluate_predictions(test_y, predictions),
                      test_examples_with_exact_training_match=int(test_matches.sum()),
                      test_without_exact_training_matches=(
                          evaluate_predictions(test_y[~test_matches], predictions[~test_matches])
                          if (~test_matches).any() else None),
                      test_overlap_policy="Post-freeze reporting only; no training, stopping, or selection changes")
        save_model(model, output / f"{method}_model.npz")
        np.savez_compressed(output / f"{method}_test_predictions.npz", y=test_y,
                            predictions=predictions, exact_training_match=test_matches)
        save_json(path, result)
        training_plot(result, output / f"{method}_training_f1.png", f"{method.upper()}: final combined-data training")
        print(f"{method.upper()} held-out test macro-F1: {result['test']['macro_f1']:.5f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="Filter training digits and save a fixed split; never reads test data")
    p.add_argument("--source", default="Assignment3-data/train_data.npy")
    p.add_argument("--data", default="data/digits")
    p.add_argument("--seed", type=int, default=2026)

    def evaluation_options(p):
        p.add_argument("--data", default="data/digits")
        p.add_argument("--config")
        p.add_argument("--out", default="runs/main")
        p.add_argument("--training-seed", type=int, default=17)

    p = sub.add_parser("pilot", help="Train one candidate, including capped diagnostics")
    evaluation_options(p)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--activation", choices=("relu", "sigmoid", "tanh"), default="relu")
    p = sub.add_parser("search")
    evaluation_options(p)
    p.add_argument("--method", choices=("ga", "bo", "random"), required=True)
    p.add_argument("--budget", type=int, default=30)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--population", type=int, default=10)
    p.add_argument("--offspring", type=int, default=5)
    p.add_argument("--mutation", type=float, default=0.25)
    p.add_argument("--initial-points", type=int, default=6)
    p.add_argument("--allow-capped", action="store_true", help="Exploratory smoke run only; cannot be frozen")
    p = sub.add_parser("validate", help="Scientific experiments; uses training/validation only")
    evaluation_options(p)
    p.add_argument("--suite", choices=("mechanics", "synthetic", "ml", "all"), default="all")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p = sub.add_parser("compare")
    p.add_argument("results", nargs="+")
    p.add_argument("--output", default="runs/comparison.png")
    p = sub.add_parser("freeze", help="Freeze both final selections without accessing test data")
    evaluation_options(p)
    p.add_argument("results", nargs="+")
    p.add_argument("--manifest", default="runs/main/decisions.json")
    p.add_argument("--final-seed", type=int, default=101)
    p = sub.add_parser("final", help="Retrain frozen selections, then and only then read held-out test data")
    p.add_argument("--data", default="data/digits")
    p.add_argument("--manifest", default="runs/main/decisions.json")
    p.add_argument("--test", default="Assignment3-data/test_data.npy")
    p.add_argument("--out", default="runs/final")
    args = parser.parse_args()
    if args.command == "prepare":
        print(json.dumps(prepare(args.source, args.data, args.seed), indent=2))
        arrays, _ = load_prepared(args.data)
        digit_contact_sheet(arrays, Path(args.data) / "digit_contact_sheet.png")
    elif args.command == "pilot":
        args.allow_capped = True
        evaluator = make_evaluator(args)
        result = evaluator.evaluate(Candidate(args.batch_size, args.activation))
        training_plot(result, Path(args.out) / f"pilot_{args.batch_size}_{args.activation}.png")
        print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))
    elif args.command == "search":
        search_command(args)
    elif args.command == "validate":
        from .validation import run_validation
        run_validation(args)
    elif args.command == "compare":
        compare_runs(args.results, args.output)
    elif args.command == "freeze":
        freeze_command(args)
    elif args.command == "final":
        final_command(args)


if __name__ == "__main__":
    main()
