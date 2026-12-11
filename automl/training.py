from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import sklearn
import scipy
from sklearn.metrics import confusion_matrix, f1_score, log_loss
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from .common import SCHEMA, digest, file_hash, read_json, save_json


def macro_f1(y, prediction):
    # Always average over ALL ten task classes, including unpredicted classes.
    return float(f1_score(y, prediction, labels=np.arange(10), average="macro", zero_division=0))


def build_model(candidate, config, seed):
    """partial_fit performs one SGD epoch and preserves optimizer state.

    A RandomState OBJECT persists the shuffle stream between epochs. An integer
    random_state could reset that stream on each partial_fit call.
    scikit-learn's activation-specific Glorot initialization is retained and disclosed.
    """
    return MLPClassifier(
        hidden_layer_sizes=(config.hidden,),
        activation={"relu": "relu", "sigmoid": "logistic", "tanh": "tanh"}[candidate.activation],
        solver="sgd", alpha=0.0, batch_size=candidate.batch_size,
        learning_rate="constant", learning_rate_init=config.learning_rate,
        momentum=config.momentum, nesterovs_momentum=False,
        shuffle=True, random_state=np.random.RandomState(seed),
        max_iter=1, tol=0, early_stopping=False,
    )


def plateau(losses, config):
    """Require two close rolling full-training loss means and low recent variation."""
    if len(losses) < max(config.min_epochs, 2 * config.window):
        return False
    previous = np.asarray(losses[-2 * config.window:-config.window])
    recent = np.asarray(losses[-config.window:])
    tol = config.abs_tolerance + config.relative_tolerance * abs(previous.mean())
    return bool(abs(previous.mean() - recent.mean()) <= tol and np.ptp(recent) <= 2 * tol)


def predict(model, x):
    # LEAF images have white backgrounds. Fixed inversion makes ink positive/sparse.
    parts = np.array_split(1.0-x, max(1, int(np.ceil(len(x)/2048))))
    return np.concatenate([model.predict(part) for part in parts])


def fit(x, y, candidate, config, seed, validation=None, fixed_epochs=None):
    if not len(y) or x.shape != (len(y), 784):
        raise ValueError("Training requires nonempty 784-feature examples")
    if fixed_epochs is not None and (not isinstance(fixed_epochs, int) or fixed_epochs < 1):
        raise ValueError("Fixed training duration must be a positive integer")
    model = build_model(candidate, config, seed)
    x = 1.0-x
    history, losses, stable = [], [], 0
    started = time.perf_counter()
    status = "fixed_epochs" if fixed_epochs is not None else "capped"
    with threadpool_limits(limits=config.threads):
        for epoch in range(1, (fixed_epochs if fixed_epochs is not None else config.max_epochs) + 1):
            model.partial_fit(x, y, classes=np.arange(10))
            probabilities = model.predict_proba(x)
            if not np.isfinite(probabilities).all():
                raise FloatingPointError("Nonfinite SGD output; failed trials are not valid fitnesses")
            train_loss = float(log_loss(y, probabilities, labels=np.arange(10)))
            entry = {"epoch": epoch, "train_loss": train_loss,
                     "train_f1": macro_f1(y, probabilities.argmax(1))}
            if validation is not None:
                entry["validation_f1"] = macro_f1(validation[1], predict(model, validation[0]))
            history.append(entry)
            losses.append(train_loss)
            stable = stable + 1 if plateau(losses, config) else 0
            if fixed_epochs is None and stable >= config.plateau_windows:
                status = "converged"
                break
    return model, {"status": status, "epochs": len(history), "history": history,
                   "seconds": time.perf_counter() - started,
                   "backend": "scikit-learn MLPClassifier.partial_fit, solver=sgd",
                   "train_f1": history[-1]["train_f1"],
                   "validation_f1": history[-1].get("validation_f1")}


def save_model(model, path):
    """Portable numeric weights, avoiding a pickled estimator as a deliverable."""
    np.savez_compressed(path, weight_input=model.coefs_[0], bias_hidden=model.intercepts_[0],
                        weight_output=model.coefs_[1], bias_output=model.intercepts_[1],
                        classes=model.classes_, activation=model.activation, input_transform="1-x")


def runtime_versions():
    return {"numpy": np.__version__, "scikit_learn": sklearn.__version__, "scipy": scipy.__version__}


def predict_saved_model(path, x):
    from scipy.special import expit
    with np.load(path, allow_pickle=False) as weights:
        if str(weights["input_transform"]) != "1-x":
            raise ValueError("Unsupported model preprocessing")
        hidden = (1.0-x) @ weights["weight_input"] + weights["bias_hidden"]
        activation = str(weights["activation"])
        if activation == "relu":
            hidden = np.maximum(hidden, 0)
        elif activation == "logistic":
            hidden = expit(hidden)
        elif activation == "tanh":
            hidden = np.tanh(hidden)
        else:
            raise ValueError("Unsupported saved activation")
        logits = hidden @ weights["weight_output"] + weights["bias_output"]
        return weights["classes"][logits.argmax(1)]


class Evaluator:
    def __init__(self, arrays, metadata, config, directory, seed=17, require_convergence=True):
        self.arrays, self.metadata, self.config = arrays, metadata, config
        self.directory, self.seed = Path(directory), seed
        self.require_convergence = require_convergence
        self.identity = {"schema": SCHEMA, "data": metadata["prepared_sha256"],
                         "config": asdict(config), "training_seed": seed,
                         "runtime": runtime_versions(),
                         "code": file_hash(Path(__file__))}
        self.signature = digest(self.identity)
        self.calls = []

    def evaluate(self, candidate):
        key = digest({**self.identity, "candidate": candidate.to_dict()})
        path = self.directory / "evaluations" / (key + ".json")
        cached = path.exists()
        if cached:
            result = read_json(path)
        else:
            a = self.arrays
            train, val = a["train"], a["val"]
            model, result = fit(a["x"][train], a["y"][train], candidate, self.config, self.seed,
                                validation=(a["x"][val], a["y"][val]))
            clean = a.get("val_clean", val)
            with threadpool_limits(limits=self.config.threads):
                result["validation_without_exact_train_matches_f1"] = (
                    macro_f1(a["y"][clean], predict(model, a["x"][clean])) if len(clean) else None)
            result["validation_without_exact_train_matches_examples"] = len(clean)
            result.update(candidate=candidate.to_dict(), seed=self.seed, key=key,
                          evaluator_signature=self.signature)
            save_json(path, result)
        self.calls.append({"candidate": candidate.to_dict(), "cached": cached,
                           "status": result["status"], "key": key})
        if self.require_convergence and result["status"] != "converged":
            raise RuntimeError(f"{candidate} hit {result['epochs']} epochs without convergence. "
                               "Inspect the saved trace and increase the cap or calibrate the shared protocol. "
                               "Do not treat a capped run as a converged objective.")
        return result

    def __call__(self, candidate):
        return self.evaluate(candidate)["validation_f1"]


def evaluate_predictions(y, predictions):
    return {"macro_f1": macro_f1(y, predictions),
            "per_class_f1": f1_score(y, predictions, labels=np.arange(10),
                                     average=None, zero_division=0).tolist(),
            "confusion_matrix": confusion_matrix(y, predictions, labels=np.arange(10)).tolist()}
