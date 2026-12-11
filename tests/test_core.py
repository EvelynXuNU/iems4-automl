from dataclasses import replace

import numpy as np
import pytest

from automl.common import Candidate, TrainConfig
from automl.data import load_prepared, prepare
from automl.search import (Individual, bayesian_search, crossover, genetic_search,
                          mutate, replace_oldest, roulette_probabilities)
from automl.training import Evaluator, fit, macro_f1, plateau, predict_saved_model


@pytest.mark.parametrize("batch,activation", [(15, "relu"), (1025, "relu"), (16.0, "relu"),
                                              (True, "relu"), (32, "softmax")])
def test_invalid_candidate(batch, activation):
    with pytest.raises(ValueError):
        Candidate(batch, activation)


def test_macro_f1_includes_missing_classes():
    assert macro_f1(np.array([0, 0]), np.array([0, 0])) == pytest.approx(0.1)


def test_roulette_zero_and_ratios():
    assert np.allclose(roulette_probabilities([0, 0]), [0.5, 0.5])
    assert np.allclose(roulette_probabilities([1, 3]), [0.25, 0.75])
    with pytest.raises(ValueError):
        roulette_probabilities([np.nan, 1])


def test_one_point_crossover_and_mutation_boundaries():
    a, b = Candidate(16, "relu"), Candidate(1024, "tanh")
    assert crossover(a, b) == (Candidate(16, "tanh"), Candidate(1024, "relu"))
    rng = np.random.default_rng(1)
    samples = [mutate(a, rng, 1, 16, 17) for _ in range(100)]
    assert {c.batch_size for c in samples} == {16, 17}
    assert {c.activation for c in samples} == {"relu", "sigmoid", "tanh"}


def test_age_replacement_ignores_fitness():
    oldest = Individual(0, Candidate(16, "relu"), 1, age=9)
    younger = Individual(1, Candidate(17, "relu"), 0.1, age=1)
    child = Individual(2, Candidate(18, "relu"), 0)
    survivors, removed = replace_oldest([oldest, younger], [child])
    assert removed == [oldest]
    assert [i.id for i in survivors] == [1, 2]
    assert younger.age == 2 and child.age == 0


def test_ga_selects_last_generation_not_history():
    calls = []
    def objective(candidate):
        calls.append(candidate)
        return 1 if len(calls) == 1 else 0.1
    result = genetic_search(objective, budget=9, population_size=3, offspring=3,
                            seed=2, low=16, high=18)
    assert result["historical_best"] == 1
    assert result["winner_fitness"] == 0.1
    final_ids = {i["id"] for i in result["generations"][-1]["population"]}
    assert result["winner_id"] in final_ids
    assert len(set(calls)) == 9


def test_zero_mutation_collapsed_population_terminates():
    result = genetic_search(lambda c: 0, budget=9, population_size=3, offspring=3,
                            mutation=0, low=16, high=18)
    assert result["complete"] and len(result["trials"]) == 9


def test_bo_mixed_space_full_coverage():
    candidates = []
    def objective(c):
        candidates.append(c)
        return float(c.activation == "tanh")
    result = bayesian_search(objective, budget=6, initial_points=3, low=16, high=17, verbose=0)
    assert result["complete"] and len(set(candidates)) == 6
    assert {c.batch_size for c in candidates} == {16, 17}
    assert {c.activation for c in candidates} == {"relu", "sigmoid", "tanh"}


def test_plateau_does_not_confuse_divergence_with_convergence():
    config = TrainConfig(min_epochs=10, max_epochs=20, window=5)
    assert plateau([1.0]*10, config)
    assert not plateau(list(np.linspace(1, 0.2, 10)), config)
    assert not plateau(list(np.linspace(0.2, 1, 10)), config)
    assert not plateau([1.0]*9, config)


def tiny_arrays():
    rng = np.random.default_rng(1)
    x = rng.random((40, 784), dtype=np.float32)
    y = np.arange(40) % 10
    return {"x": x, "y": y, "train": np.arange(30), "val": np.arange(30, 40)}


def test_training_reproducibility_capped_and_cache_policy(tmp_path):
    arrays = tiny_arrays()
    config = TrainConfig(hidden=8, min_epochs=4, max_epochs=4, window=2)
    candidate = Candidate(16, "relu")
    a = fit(arrays["x"][:30], arrays["y"][:30], candidate, config, seed=8)[1]
    b = fit(arrays["x"][:30], arrays["y"][:30], candidate, config, seed=8)[1]
    assert a["history"] == b["history"]
    assert a["status"] == "capped"
    meta = {"prepared_sha256": "test-fixture"}
    evaluator = Evaluator(arrays, meta, config, tmp_path, require_convergence=False)
    evaluator.evaluate(candidate)
    evaluator.evaluate(candidate)
    assert [c["cached"] for c in evaluator.calls] == [False, True]
    strict = Evaluator(arrays, meta, config, tmp_path, require_convergence=True)
    with pytest.raises(RuntimeError, match="without convergence"):
        strict(candidate)
    changed = Evaluator(arrays, meta, replace(config, learning_rate=0.01), tmp_path)
    assert changed.signature != strict.signature


def test_prepare_filters_digits_preserves_provenance_and_split(tmp_path):
    records = []
    for _ in range(2):
        labels = np.tile(np.arange(12), 10).astype(np.int32)
        records.append({"images": np.zeros((len(labels), 28, 28), dtype=np.float32), "labels": labels})
    path = tmp_path / "train_data.npy"
    np.save(path, np.array(records, dtype=object))
    meta = prepare(path, tmp_path / "prepared")
    arrays, _ = load_prepared(tmp_path / "prepared")
    assert meta["digit_examples"] == 200
    assert meta["train_examples"] == 160 and meta["validation_examples"] == 40
    assert not set(arrays["train"]) & set(arrays["val"])
    assert arrays["y"].max() == 9
    assert len(np.unique(arrays["row"])) == 200
    assert prepare(path, tmp_path / "prepared") == meta
    with pytest.raises(ValueError, match="differs"):
        prepare(path, tmp_path / "prepared", seed=9)
    with open(tmp_path / "prepared" / "digits.npz", "ab") as f:
        f.write(b"corruption")
    with pytest.raises(ValueError, match="checksum"):
        load_prepared(tmp_path / "prepared")


def test_freeze_rejects_exploratory_without_test_access(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from automl import cli
    from automl.common import save_json
    evaluator = SimpleNamespace(signature="fixture")
    monkeypatch.setattr(cli, "make_evaluator", lambda args: evaluator)
    result = tmp_path / "exploratory.json"
    save_json(result, {"complete": True, "exploratory": True, "evaluator_signature": "fixture"})
    args = SimpleNamespace(results=[str(result)])
    monkeypatch.setattr(cli, "load_digit_records", lambda *args: pytest.fail("Test data was accessed"))
    with pytest.raises(ValueError, match="converged"):
        cli.freeze_command(args)


def test_final_rejects_tampered_manifest_before_opening_test(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from automl import cli
    from automl.common import save_json
    path = tmp_path / "manifest.json"
    save_json(path, {"decision_hash": "invalid", "training_seed": 17})
    monkeypatch.setattr(cli, "load_digit_records", lambda *args: pytest.fail("Test data was accessed"))
    with pytest.raises(ValueError, match="edited"):
        cli.final_command(SimpleNamespace(manifest=path))


def test_final_rejects_changed_protocol_before_any_data_load(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from automl import cli
    from automl.common import digest, save_json
    path = tmp_path / "manifest.json"
    manifest = {"protocol_code_sha256": {"data.py": "changed-protocol"}}
    manifest["decision_hash"] = digest(manifest)
    save_json(path, manifest)
    monkeypatch.setattr(cli, "load_prepared", lambda *a: pytest.fail("Data loaded before protocol check"))
    monkeypatch.setattr(cli, "load_digit_records", lambda *a: pytest.fail("Held-out data accessed"))
    with pytest.raises(ValueError, match="Protocol implementation changed"):
        cli.final_command(SimpleNamespace(manifest=path))


def test_frozen_final_workflow_on_synthetic_fixture(tmp_path, monkeypatch):
    """Exercise final retraining and test isolation without touching real held-out data."""
    from types import SimpleNamespace
    from dataclasses import asdict
    from automl import cli
    from automl.common import read_json, save_json
    rng = np.random.default_rng(7)
    source = tmp_path / "fixture_train.npy"
    test = tmp_path / "fixture_test.npy"
    for path, count in ((source, 100), (test, 20)):
        np.save(path, np.array([{"images": rng.random((count, 28, 28), dtype=np.float32),
                                "labels": (np.arange(count) % 10).astype(np.int32)}], dtype=object))
    # A known image overlap must be disclosed after freezing, without changing
    # either the primary metric or the frozen model's training decisions.
    fixture_test = np.load(test, allow_pickle=True)
    fixture_test[0]["images"][0] = np.load(source, allow_pickle=True)[0]["images"][0]
    np.save(test, fixture_test)
    data = tmp_path / "data"
    prepare(source, data)
    arrays, meta = load_prepared(data)
    config = TrainConfig(hidden=4, min_epochs=4, max_epochs=4, window=2,
                         plateau_windows=1, abs_tolerance=100)
    evaluator = Evaluator(arrays, meta, config, tmp_path / "evaluations")
    results = []
    for method in ("ga", "bo"):
        path = tmp_path / f"{method}.json"
        save_json(path, {"method": method, "complete": True, "exploratory": False,
                         "evaluator_signature": evaluator.signature, "seed": 1, "budget": 4,
                         "winner": Candidate(16, "relu").to_dict()})
        results.append(path)
    monkeypatch.setattr(cli, "make_evaluator", lambda args: evaluator)
    real_loader, accesses = cli.load_digit_records, []
    def tracked_loader(path):
        accesses.append(path)
        return real_loader(path)
    monkeypatch.setattr(cli, "load_digit_records", tracked_loader)
    manifest = tmp_path / "decisions.json"
    cli.freeze_command(SimpleNamespace(results=results, training_seed=17, final_seed=101, manifest=manifest))
    assert not accesses
    args = SimpleNamespace(manifest=manifest, data=data, test=test, out=tmp_path / "final")
    cli.final_command(args)
    assert accesses == [test]
    for method in ("ga", "bo"):
        result = read_json(args.out / f"{method}_final.json")
        assert result["test_examples"] == 20 and result["status"] == "fixed_epochs"
        assert result["test_examples_with_exact_training_match"] == 1
        assert np.asarray(result["test_without_exact_training_matches"]["confusion_matrix"]).sum() == 19
        assert (args.out / f"{method}_model.npz").exists()
        assert (args.out / f"{method}_training_f1.png").exists()
        with np.load(args.out / f"{method}_test_predictions.npz") as predictions:
            test_x = np.load(test, allow_pickle=True)[0]["images"].reshape(-1, 784)
            assert np.array_equal(predict_saved_model(args.out / f"{method}_model.npz", test_x),
                                  predictions["predictions"])
    cli.final_command(args)
    assert accesses == [test]  # Reusing existing results does not reload held-out labels.


def test_atomic_checkpoint_handles_concurrent_writers(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from automl.common import read_json, save_json
    path = tmp_path / "shared.json"
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: save_json(path, {"complete_value": i}), range(20)))
    assert read_json(path)["complete_value"] in range(20)
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.filterwarnings("error:Training interrupted by user.*:UserWarning")
def test_interrupted_sgd_is_not_cached_as_a_complete_trial(tmp_path, monkeypatch):
    from sklearn.neural_network import MLPClassifier
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(MLPClassifier, "_backprop", interrupt)
    arrays = tiny_arrays()
    config = TrainConfig(hidden=4, min_epochs=4, max_epochs=4, window=2)
    evaluator = Evaluator(arrays, {"prepared_sha256": "fixture"}, config, tmp_path,
                          require_convergence=False)
    with pytest.raises(UserWarning, match="Training interrupted"):
        evaluator.evaluate(Candidate(16, "relu"))
    assert not list(tmp_path.rglob("*.json"))
