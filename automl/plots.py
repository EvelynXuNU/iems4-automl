from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import ACTIVATIONS, read_json

plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 140, "savefig.bbox": "tight"})


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def digit_contact_sheet(arrays, path):
    fig, axes = plt.subplots(3, 10, figsize=(12, 4))
    for label in range(10):
        ids = np.flatnonzero(arrays["y"] == label)[:3]
        for row, index in enumerate(ids):
            axes[row, label].imshow(arrays["x"][index].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
            axes[row, label].axis("off")
            if row == 0:
                axes[row, label].set_title(str(label))
    fig.suptitle("Training records only: digit-label mapping")
    _save(fig, path)


def search_plots(result, directory):
    directory = Path(directory)
    trials, method = result["trials"], result["method"]
    fig, ax = plt.subplots(figsize=(7, 4))
    scores = np.array([t["fitness"] for t in trials])
    ax.plot(np.arange(1, len(scores)+1), np.maximum.accumulate(scores), marker=".")
    ax.set(xlabel="Completed unique objective evaluations", ylabel="Best validation macro-F1",
           title=f"{method.upper()}: search progress")
    _save(fig, directory / "progress.png")
    if method == "ga":
        generations = result["generations"]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot([g["generation"] for g in generations], [g["mean"] for g in generations],
                marker="o", label="Population mean")
        ax.plot([g["generation"] for g in generations], [g["maximum"] for g in generations],
                marker="o", label="Population maximum")
        ax.set(xlabel="Generation", ylabel="Validation macro-F1", title="GA population fitness")
        ax.legend()
        _save(fig, directory / "population_fitness.png")
        # Original diagnostic: each point is an individual alive in one generation.
        # Lines show genetic parentage at birth, marker area shows survival age.
        fig, ax = plt.subplots(figsize=(10, 6))
        births = {i["id"]: next(t["generation"] for t in trials if t["evaluation"]-1 == i["id"])
                  for i in result["individuals"]}
        for ind in result["individuals"]:
            for parent in ind["parents"]:
                ax.plot([births[parent], births[ind["id"]]], [parent, ind["id"]],
                        color="0.8", linewidth=0.6, zorder=0)
        points = [(g["generation"], i) for g in generations for i in g["population"]]
        scatter = ax.scatter([g for g, i in points], [i["id"] for g, i in points],
                             c=[i["fitness"] for g, i in points],
                             s=[25+18*i["age"] for g, i in points], cmap="viridis")
        fig.colorbar(scatter, ax=ax, label="Validation macro-F1")
        ax.set(xlabel="Generation", ylabel="Individual birth ID",
               title="GA genealogy: connections = parents; point area = age")
        _save(fig, directory / "genealogy.png")
    if method == "bo":
        fig, axes = plt.subplots(2, 1, figsize=(9, 7), gridspec_kw={"height_ratios": [2, 1]})
        # Original search atlas combines chronology, categories, score, and revisit avoidance.
        improvement_ids = set()
        incumbent = -1
        for trial in trials:
            if trial["fitness"] > incumbent:
                improvement_ids.add(trial["evaluation"])
                incumbent = trial["fitness"]
        for index, activation in enumerate(ACTIVATIONS):
            selected = [t for t in trials if t["candidate"]["activation"] == activation]
            label_positions = [[] for _ in range(4)]
            for t in sorted(selected, key=lambda t: t["candidate"]["batch_size"]):
                b = t["candidate"]["batch_size"]
                axes[0].scatter(b, index, c=[t["fitness"]], vmin=float(scores.min()),
                                vmax=float(scores.max())+1e-8, cmap="viridis", s=110)
                if len(trials) <= 20 or t["evaluation"] in improvement_ids:
                    level = next((i for i, positions in enumerate(label_positions)
                                  if all(abs(b-other) > 55 for other in positions)), 3)
                    label_positions[level].append(b)
                    axes[0].annotate(str(t["evaluation"]), (b, index), xytext=(0, 10+15*level),
                                     textcoords="offset points", ha="center", fontsize=10,
                                     arrowprops={"arrowstyle": "-", "color": "0.65", "lw": 0.5})
        number_meaning = "evaluation order" if len(trials) <= 20 else "improving evaluations"
        axes[0].set(yticks=range(3), yticklabels=ACTIVATIONS, ylim=(-0.5, 2.6),
                    xlabel="Integer batch size", title=f"BO search atlas: numbers = {number_meaning}")
        norm = matplotlib.colors.Normalize(vmin=float(scores.min()), vmax=float(scores.max())+1e-8)
        fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap="viridis"),
                     ax=axes[0], label="Validation macro-F1")
        axes[1].plot(range(1, len(scores)+1), scores, "o-", label="Observed score")
        axes[1].plot(range(1, len(scores)+1), np.maximum.accumulate(scores), label="Incumbent")
        axes[1].set(xlabel="Evaluation order", ylabel="Validation macro-F1")
        axes[1].legend()
        _save(fig, directory / "search_atlas.png")


def training_plot(result, path, title="Training trajectory"):
    history = result["history"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([h["epoch"] for h in history], [h["train_f1"] for h in history], label="Training")
    if history[0].get("validation_f1") is not None:
        ax.plot([h["epoch"] for h in history], [h["validation_f1"] for h in history], label="Validation")
    ax.set(xlabel="Epoch", ylabel="Macro-F1", title=title)
    ax.legend()
    _save(fig, path)


def compare_runs(paths, output):
    results = [read_json(p) for p in paths]
    signatures = {r["evaluator_signature"] for r in results}
    budgets = {r["budget"] for r in results}
    if len(signatures) != 1 or len(budgets) != 1:
        raise ValueError("Comparison requires identical evaluation protocol and budget")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for r in results:
        scores = np.maximum.accumulate([t["fitness"] for t in r["trials"]])
        label = f"{r['method'].upper()} seed {r['seed']}"
        line, = axes[0].plot(np.arange(1, len(scores)+1), scores, label=label)
        axes[1].plot([t["elapsed_seconds"] for t in r["trials"]], scores, label=label)
        if r["method"] == "ga":
            axes[0].scatter(len(scores), r["winner_fitness"], marker="x", s=70,
                            color=line.get_color(), label="GA final selection", zorder=5)
            axes[1].scatter(r["trials"][-1]["elapsed_seconds"], r["winner_fitness"],
                            marker="x", s=70, color=line.get_color(), zorder=5)
    axes[0].set(xlabel="Unique objective evaluations", ylabel="Best validation macro-F1")
    axes[1].set(xlabel="Elapsed seconds (includes cache effects)", ylabel="Best validation macro-F1")
    axes[0].set_title("Search history and final GA selection")
    axes[1].set_title("Timing includes concurrency and cache reuse")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.08),
               ncol=4, fontsize=11)
    _save(fig, output)
