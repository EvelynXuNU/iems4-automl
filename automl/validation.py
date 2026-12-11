"""Quantitative validation experiments, separate from software regression tests.

Every output includes a stated hypothesis, measured evidence, and interpretation.
Nothing in this module opens the held-out test file.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import GroupShuffleSplit

from .common import Candidate, read_json, save_json
from .data import load_prepared
from .plots import _save, training_plot
from .search import (Individual, bayesian_search, crossover, domain, genetic_search,
                     random_search, replace_oldest, roulette_probabilities)
from .training import Evaluator, evaluate_predictions, fit, macro_f1, predict


def mechanics_experiment():
    rng = np.random.default_rng(810)
    draws = 100_000
    expected = roulette_probabilities([0.1, 0.2, 0.7])
    measured = np.bincount(rng.choice(3, size=draws, p=expected), minlength=3) / draws
    zero = roulette_probabilities([0, 0, 0])
    uniform = np.bincount(rng.choice(3, size=draws, p=zero), minlength=3) / draws
    population = [Individual(i, Candidate(16+i, "relu"), 1-i/10, age=i) for i in range(5)]
    child = Individual(5, Candidate(100, "tanh"), 0.01)
    survivors, removed = replace_oldest(population, [child])
    first, second = Candidate(16, "relu"), Candidate(1024, "sigmoid")
    crossed = crossover(first, second)
    return {
        "hypothesis": "Roulette frequencies follow fitness ratios; zero fitness is uniform; oldest dies regardless of fitness.",
        "draws": draws, "expected": expected.tolist(), "measured": measured.tolist(),
        "maximum_probability_error": float(np.max(np.abs(measured-expected))),
        "zero_fitness_measured": uniform.tolist(),
        "zero_fitness_maximum_error": float(np.max(np.abs(uniform-1/3))),
        "removed_ids": [i.id for i in removed], "expected_removed_ids": [4],
        "survivor_ids": [i.id for i in survivors],
        "crossover_children": [c.to_dict() for c in crossed],
        "interpretation": "Mechanics evidence supports the specified operators; it does not establish ML search quality.",
        "pass": bool(np.max(np.abs(measured-expected)) < 0.01 and
                     np.max(np.abs(uniform-1/3)) < 0.01 and removed[0].id == 4),
    }


def synthetic_experiment(seeds, output):
    """Finite mixed search space: exact optimum and flat-objective stress test."""
    output = Path(output)
    space = domain(16, 31)

    def surface(candidate):
        penalty = {"relu": 0.13, "sigmoid": 0.25, "tanh": 0}[candidate.activation]
        return float(max(0, 1-0.004*(candidate.batch_size-23)**2-penalty))

    oracle = max(surface(c) for c in space)
    records = []
    for seed in seeds:
        for method, function in (("ga", genetic_search), ("bo", bayesian_search), ("random", random_search)):
            kwargs = {"budget": 18, "seed": seed, "low": 16, "high": 31}
            if method == "ga":
                kwargs.update(population_size=6, offspring=3)
            elif method == "bo":
                kwargs.update(initial_points=4, verbose=0)
            run = function(surface, **kwargs)
            save_json(output / f"{method}_seed{seed}.json", run)
            selected = surface(Candidate(**run["winner"]))
            records.append({"method": method, "seed": seed, "selected_fitness": selected,
                            "regret": oracle-selected, "found_exact_optimum": selected == oracle,
                            "best_seen_regret": oracle-max(t["fitness"] for t in run["trials"])})
    # Flat objectives must terminate, produce valid candidates, and handle all-zero GA weights.
    flat_ga = genetic_search(lambda c: 0.0, budget=18, seed=8, population_size=6,
                             offspring=3, mutation=0, low=16, high=31)
    flat_bo = bayesian_search(lambda c: 0.0, budget=10, seed=8, initial_points=3,
                              low=16, high=31, verbose=0)
    summary = {
        "hypothesis": "Optimizers should reduce regret on a known mixed objective; flat fitness should not stall either method.",
        "domain_size": len(space), "oracle_fitness": oracle,
        "oracle_candidate": Candidate(23, "tanh").to_dict(), "budget": 18,
        "records": records,
        "aggregate": {method: {
            "mean_regret": float(np.mean([r["regret"] for r in records if r["method"] == method])),
            "success_fraction": float(np.mean([r["found_exact_optimum"] for r in records if r["method"] == method])),
        } for method in ("ga", "bo", "random")},
        "flat_ga_unique_evaluations": len(flat_ga["trials"]),
        "flat_ga_duplicate_proposals": flat_ga["duplicate_proposals"],
        "flat_bo_unique_evaluations": len(flat_bo["trials"]),
        "interpretation": "Exact finite-domain regret tests optimizer behavior, not performance guarantees on neural networks. GA final-generation regret can exceed best-seen regret because survival is age-based.",
    }
    save_json(output / "summary.json", summary)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for index, method in enumerate(("ga", "bo", "random")):
        values = [r["regret"] for r in records if r["method"] == method]
        ax.scatter(np.full(len(values), index), values)
    ax.set(xticks=range(3), xticklabels=["GA", "BO", "Random"],
           ylabel="Selected-solution regret", title="Known-objective recovery across search seeds")
    _save(fig, output / "regret.png")
    return summary


def ml_experiments(args):
    from .cli import configuration
    arrays, meta = load_prepared(args.data)
    config = configuration(args.config)
    directory = Path(args.out) / "validation" / "ml"
    directory.mkdir(parents=True, exist_ok=True)
    evaluator = Evaluator(arrays, meta, config, directory, args.training_seed)
    x, y = arrays["x"], arrays["y"]
    train, val = arrays["train"], arrays["val"]
    summary = {"protocol": asdict(config), "training_seed": args.training_seed,
               "test_accessed": False, "experiments": {}}

    def record(name, value):
        summary["experiments"][name] = value
        save_json(directory / "summary.json", summary)
        print(f"Saved ML validation experiment: {name}", flush=True)

    # Small exact REAL-ML domain. These are actual batch sizes, not surrogate encodings.
    restricted = domain(16, 18)
    table = {c: evaluator(c) for c in restricted}
    oracle = max(table.values())
    restricted_runs = []
    for seed in args.seeds:
        for method, function in (("ga", genetic_search), ("bo", bayesian_search), ("random", random_search)):
            kw = dict(budget=6, seed=seed, low=16, high=18)
            if method == "ga":
                kw.update(population_size=3, offspring=3)
            elif method == "bo":
                kw.update(initial_points=3, verbose=0)
            run = function(table.__getitem__, **kw)
            selected = table[Candidate(**run["winner"])]
            restricted_runs.append({"method": method, "seed": seed,
                                    "selected_f1": selected, "regret": oracle-selected})
            save_json(directory / f"restricted_{method}_seed{seed}.json", run)
    record("restricted_ml_oracle", {
        "hypothesis": "Each search should recover competitive configurations against an exactly measured ML reference.",
        "domain": [c.to_dict() for c in restricted],
        "scores": [{"candidate": c.to_dict(), "f1": f} for c, f in table.items()],
        "oracle_f1": oracle, "search_budget": 6, "records": restricted_runs,
        "interpretation": "Exact only for B in {16,17,18}; this diagnoses activation choice and search behavior, not full-range optimality.",
    })

    # Freeze these probes before any test access; inspect both domain extremes and saturation-prone activation.
    probes = [Candidate(16, "relu"), Candidate(128, "tanh"), Candidate(1024, "sigmoid")]
    convergence = []
    for c in probes:
        base = evaluator.evaluate(c)
        _, extended = fit(x[train], y[train], c, config, args.training_seed,
                          validation=(x[val], y[val]), fixed_epochs=2*base["epochs"])
        save_json(directory / f"extended_{c.batch_size}_{c.activation}.json", extended)
        training_plot(extended, directory / f"extended_{c.batch_size}_{c.activation}.png",
                      f"Convergence audit: B={c.batch_size}, {c.activation}")
        convergence.append({"candidate": c.to_dict(), "base_epochs": base["epochs"],
                            "base_f1": base["validation_f1"], "extended_f1": extended["validation_f1"],
                            "f1_change": extended["validation_f1"]-base["validation_f1"],
                            "base_loss": base["history"][-1]["train_loss"],
                            "extended_loss": extended["history"][-1]["train_loss"]})
    record("convergence", {
        "hypothesis": "Doubling the selected training duration should not materially change validation F1 or reverse rankings.",
        "probes": convergence,
        "material_f1_change_threshold": 0.01,
        "within_material_change_threshold": all(abs(r["f1_change"]) <= 0.01 for r in convergence),
        "rank_correlation": float(spearmanr([r["base_f1"] for r in convergence],
                                           [r["extended_f1"] for r in convergence]).statistic),
        "interpretation": "The 0.01 absolute macro-F1 threshold was declared before these main-protocol audits. Exceedances or rank reversals challenge the convergence protocol; inspect before main search.",
    })

    rng = np.random.default_rng(907)
    candidate = Candidate(32, "relu")
    subset = np.concatenate([rng.choice(train[y[train] == k], size=12, replace=False) for k in range(10)])
    _, tiny = fit(x[subset], y[subset], candidate, config, args.training_seed, fixed_epochs=400)
    save_json(directory / "tiny_overfit_trace.json", tiny)
    record("tiny_overfit", {
        "hypothesis": "A sufficiently expressive network should memorize 120 balanced examples.",
        "examples": len(subset), "epochs": tiny["epochs"], "train_f1": tiny["train_f1"],
        "diagnostic_threshold": 0.98, "pass": tiny["train_f1"] >= 0.98,
    })

    shuffled_y = rng.permutation(y[train])
    _, shuffled = fit(x[train], shuffled_y, Candidate(128, "relu"), config,
                      args.training_seed, validation=(x[val], y[val]), fixed_epochs=150)
    save_json(directory / "shuffled_labels_trace.json", shuffled)
    # Empirical chance baseline retains the validation class histogram.
    null_scores = [macro_f1(y[val], rng.permutation(y[val])) for _ in range(500)]
    upper = float(np.quantile(null_scores, 0.99))
    record("shuffled_labels", {
        "hypothesis": "Training on permuted labels should yield validation scores near a class-balanced chance baseline.",
        "validation_f1": shuffled["validation_f1"], "train_f1": shuffled["train_f1"],
        "null_mean": float(np.mean(null_scores)), "null_99th_percentile": upper,
        "flag_above_null": shuffled["validation_f1"] > upper,
        "interpretation": "A high score warrants investigation of leakage or unexpected structure; one flag is not proof of leakage.",
    })

    # Seed sensitivity of fixed, preselected probes, without changing the GA final-generation rule.
    records = []
    for c in probes:
        for seed in args.seeds:
            ev = Evaluator(arrays, meta, config, directory / "seed_sensitivity", seed=seed)
            r = ev.evaluate(c)
            records.append({"candidate": c.to_dict(), "seed": seed,
                            "validation_f1": r["validation_f1"], "epochs": r["epochs"]})
    record("training_seed_sensitivity", {
        "hypothesis": "An apparent hyperparameter advantage should exceed ordinary training-seed variability.",
        "records": records,
        "interpretation": "Report score spreads; small single-seed differences cannot establish superiority.",
    })

    # Writer-disjoint diagnostic: all decisions still use only the supplied training file.
    group_train, group_val = next(GroupShuffleSplit(n_splits=1, test_size=0.2,
                                                  random_state=2026).split(x, y, arrays["client"]))
    c = Candidate(128, "relu")
    model, grouped = fit(x[group_train], y[group_train], c, config, args.training_seed,
                         validation=(x[group_val], y[group_val]))
    regular = evaluator.evaluate(c)
    diagnostics = evaluate_predictions(y[group_val], predict(model, x[group_val]))
    record("writer_disjoint", {
        "hypothesis": "Image-level validation may be optimistic when writers overlap.",
        "candidate": c.to_dict(), "group_train_examples": len(group_train),
        "group_validation_examples": len(group_val), "status": grouped["status"],
        "writer_overlap": len(set(arrays["client"][group_train]) & set(arrays["client"][group_val])),
        "pooled_validation_f1": regular["validation_f1"], "group_validation": diagnostics,
        "interpretation": "This tests split sensitivity with unequal sample counts; it does not isolate writer shift causally.",
    })
    return summary


def run_validation(args):
    output = Path(args.out) / "validation"
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Provide distinct replication seeds")
    if args.suite in ("mechanics", "all"):
        result = mechanics_experiment()
        save_json(output / "mechanics.json", result)
        print(f"Operator validation pass: {result['pass']}", flush=True)
    if args.suite in ("synthetic", "all"):
        result = synthetic_experiment(args.seeds, output / "synthetic")
        print(f"Known-objective evidence: {result['aggregate']}", flush=True)
    if args.suite in ("ml", "all"):
        ml_experiments(args)
