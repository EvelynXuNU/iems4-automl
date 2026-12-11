from __future__ import annotations

from pathlib import Path
import hashlib
from collections import defaultdict

import numpy as np
from sklearn.model_selection import train_test_split

from .common import SCHEMA, file_hash, read_json, save_json

LABEL_SOURCE = "https://github.com/TalwalkarLab/leaf/blob/master/data/femnist/preprocess/data_to_json.py"


def duplicate_audit(arrays):
    hashes = [hashlib.sha256(row.tobytes()).hexdigest() for row in arrays["x"]]
    groups = defaultdict(list)
    for i, h in enumerate(hashes):
        groups[h].append(i)
    train_hashes = {hashes[i] for i in arrays["train"]}
    clean_val = np.array([i for i in arrays["val"] if hashes[i] not in train_hashes], dtype=np.int64)
    audit = {
        "unique_images": len(groups), "duplicate_extra_copies": len(hashes)-len(groups),
        "conflicting_label_image_groups": sum(len(set(arrays["y"][ids])) > 1 for ids in groups.values()),
        "validation_examples_with_exact_training_match": len(arrays["val"])-len(clean_val),
        "clean_validation_examples": len(clean_val),
        "policy": "Preserve the specified primary split; additionally report validation F1 excluding exact training-image matches.",
    }
    return audit, clean_val


def load_digit_records(path):
    """Load the supplied trusted course object array; never unpickle other inputs.

    LEAF's relabel_class maps decimal labels 0..9 to digits, 10..61 to letters.
    Client IDs and original row IDs are preserved after filtering.
    """
    records = np.load(path, allow_pickle=True)
    xs, ys, clients, rows = [], [], [], []
    offset = 0
    original_counts = np.zeros(62, dtype=int)
    for client_id, record in enumerate(records):
        x, y = np.asarray(record["images"]), np.asarray(record["labels"])
        if y.ndim != 1 or x.shape != (len(y), 28, 28) or not np.issubdtype(y.dtype, np.integer):
            raise ValueError("Expected 28x28 images and integer LEAF labels")
        if not len(y):
            continue
        if np.any((y < 0) | (y > 61)) or not np.isfinite(x).all():
            raise ValueError("Invalid labels or nonfinite images")
        if x.min() < 0 or x.max() > 1:
            raise ValueError("Supplied LEAF pixels must already be scaled to [0,1]")
        original_counts += np.bincount(y, minlength=62)
        keep = y < 10
        xs.append(x[keep].astype(np.float32).reshape(-1, 784))
        ys.append(y[keep].astype(np.int64))
        clients.append(np.full(keep.sum(), client_id, dtype=np.int64))
        rows.append(np.arange(offset, offset + len(y))[keep])
        offset += len(y)
    if not xs or sum(map(len, ys)) == 0:
        raise ValueError("No digits found")
    return tuple(np.concatenate(a) for a in (xs, ys, clients, rows)), original_counts


def prepare(source, destination, seed=2026):
    source, destination = Path(source), Path(destination)
    sha = file_hash(source)
    meta_path = destination / "metadata.json"
    if meta_path.exists():
        meta = read_json(meta_path)
        if meta["source_sha256"] != sha or meta["split_seed"] != seed:
            raise ValueError("Prepared data differs: use a new output directory")
        if "duplicate_audit" not in meta:
            with np.load(destination / "digits.npz", allow_pickle=False) as f:
                meta["duplicate_audit"] = duplicate_audit({k: f[k] for k in f.files})[0]
            save_json(meta_path, meta)
        return meta
    (x, y, client, row), original_counts = load_digit_records(source)
    train, val = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed)
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination / "digits.npz", x=x, y=y, client=client, row=row,
                        train=train, val=val)
    meta = {
        "schema": SCHEMA, "source_sha256": sha, "split_seed": seed,
        "label_source": LABEL_SOURCE, "labels": "LEAF labels 0..9 only",
        "raw_examples": int(original_counts.sum()), "digit_examples": len(y),
        "train_examples": len(train), "validation_examples": len(val),
        "clients_with_digits": int(len(np.unique(client))),
        "digit_counts": np.bincount(y, minlength=10).tolist(),
        "train_counts": np.bincount(y[train], minlength=10).tolist(),
        "validation_counts": np.bincount(y[val], minlength=10).tolist(),
        "prepared_sha256": file_hash(destination / "digits.npz"),
        "split_policy": "pooled image-level stratified 80/20; writers may overlap",
        "test_accessed": False,
        "duplicate_audit": duplicate_audit({"x": x, "y": y, "train": train, "val": val})[0],
    }
    save_json(meta_path, meta)
    return meta


def load_prepared(directory):
    directory = Path(directory)
    meta = read_json(directory / "metadata.json")
    if file_hash(directory / "digits.npz") != meta["prepared_sha256"]:
        raise ValueError("Prepared dataset checksum mismatch")
    with np.load(directory / "digits.npz", allow_pickle=False) as f:
        arrays = {k: f[k].copy() for k in f.files}
    arrays["val_clean"] = duplicate_audit(arrays)[1]
    return arrays, meta
