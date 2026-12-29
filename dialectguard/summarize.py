"""Turn results/*.json into tables (summary.md) and figures.   Owner: Abdallah

    python -m dialectguard.summarize
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .config import DIALECTS, LABELS, RESULTS_DIR

FIGURES = RESULTS_DIR / "figures"
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#e4e3dc"
BLUES = LinearSegmentedColormap.from_list("blues", ["#eef5fd", "#86b6ef", "#104281"])
MAIN = ["logreg", "svm", "marbert", "arabert", "camelbert"]

plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 200})


# Read every results/*.json that has test scores.
def load_results() -> dict:
    out = {}
    for path in sorted(RESULTS_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "test" in data:
            out[path.stem] = data
    return out


def save(figure, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / name, bbox_inches="tight", facecolor="white")
    plt.close(figure)


# Figure: test macro-F1 of each model, with its 95% interval.
def comparison(results, names):
    scores = [results[n]["test"]["macro_f1"] for n in names]
    low = [s - results[n]["test"]["macro_f1_ci95"][0] for n, s in zip(names, scores)]
    high = [results[n]["test"]["macro_f1_ci95"][1] - s for n, s in zip(names, scores)]
    figure, axis = plt.subplots(figsize=(6.5, 0.5 * len(names) + 1))
    y = np.arange(len(names))
    axis.barh(y, scores, height=0.6, color=BLUE, xerr=[low, high],
              error_kw={"ecolor": INK, "lw": 1, "capsize": 3})
    for i, score in enumerate(scores):
        axis.text(score + high[i] + 0.01, i, f"{score:.3f}", va="center")
    axis.set_yticks(y, names)
    axis.invert_yaxis()
    axis.set_xlim(0, 1)
    axis.set_xlabel("test macro-F1 (line = 95% interval)")
    axis.set_title("Model comparison", loc="left", color=INK)
    save(figure, "model_comparison.png")


# Shared drawing code for the coloured tables.
def heatmap(axis, values, rows, columns, shares, formats):
    axis.imshow(shares, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(columns)):
            axis.text(j, i, formats(values[i][j]), ha="center", va="center",
                      color="white" if shares[i][j] > 0.6 else INK)
    axis.set_xticks(range(len(columns)), columns)
    axis.set_yticks(range(len(rows)), rows)
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)


# Figure: score of each model on each dialect.
def per_dialect(results, names):
    values = np.array([[results[n]["test"]["per_dialect"][d]["macro_f1"] for d in DIALECTS]
                       for n in names])
    figure, axis = plt.subplots(figsize=(6.5, 0.5 * len(names) + 1))
    heatmap(axis, values, names, DIALECTS, values, lambda v: f"{v:.2f}")
    axis.set_title("Test macro-F1 by dialect", loc="left", color=INK)
    save(figure, "per_dialect.png")


# Figure: the two kinds of mistake, per dialect.
def mistakes(results, best):
    data = results[best]["test"]["per_dialect"]
    figure, axes = plt.subplots(1, 2, figsize=(7.5, 2.8), sharey=True)
    for axis, key, title in zip(axes, ["false_positive_rate", "missed_harm_rate"],
                                ["Clean wrongly flagged", "Harmful let through"]):
        values = [data[d][key] for d in DIALECTS]
        axis.barh(DIALECTS, values, height=0.6, color=BLUE)
        for i, value in enumerate(values):
            axis.text(value + 0.01, i, f"{value:.0%}", va="center")
        axis.set_xlim(0, max(values) * 1.3 + 0.05)
        axis.set_title(title, loc="left", color=INK, fontsize=10)
    axes[0].invert_yaxis()
    figure.suptitle(f"Errors by dialect ({best})", x=0.02, ha="left")
    figure.tight_layout()
    save(figure, "errors_by_dialect.png")


# Figure: which classes get mixed up.
def confusion(results, best):
    counts = np.array(results[best]["test"]["confusion_matrix"])
    shares = counts / counts.sum(1, keepdims=True).clip(1)
    values = [[(counts[i][j], shares[i][j]) for j in range(3)] for i in range(3)]
    figure, axis = plt.subplots(figsize=(4.5, 3.6))
    heatmap(axis, values, LABELS, LABELS, shares, lambda v: f"{v[1]:.0%}\n({v[0]})")
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    axis.set_title(f"Confusion matrix ({best}, test)", loc="left", color=INK)
    save(figure, "confusion_matrix.png")


# Figure: score with the dialect in training and with it left out.
def cross_dialect(results, best):
    seen = [results[best]["test"]["per_dialect"][d]["macro_f1"] for d in DIALECTS]
    unseen = [results[f"lodo_{d}"]["test"]["per_dialect"][d]["macro_f1"] for d in DIALECTS]
    figure, axis = plt.subplots(figsize=(6.5, 3.2))
    x = np.arange(len(DIALECTS))
    for offset, values, colour, label in [(-0.19, seen, BLUE, "dialect in training"),
                                          (0.19, unseen, ORANGE, "dialect left out")]:
        axis.bar(x + offset, values, width=0.35, color=colour, label=label)
        for position, value in zip(x + offset, values):
            axis.text(position, value + 0.01, f"{value:.2f}", ha="center", fontsize=9)
    axis.set_xticks(x, DIALECTS)
    axis.set_ylim(0, 1)
    axis.set_ylabel("macro-F1")
    axis.legend(frameon=False, ncols=2, loc="upper left")
    axis.set_title("Does the model transfer to an unseen dialect?", loc="left", color=INK)
    save(figure, "cross_dialect.png")


# One results table in Markdown.
def table(results, split) -> str:
    lines = ["| Model | Macro-F1 | 95% interval | Accuracy | Hate F1 | Clean wrongly flagged "
             "| Harmful let through |", "|---|---|---|---|---|---|---|"]
    for name, data in results.items():
        if split not in data:
            continue
        r = data[split]
        low, high = r["macro_f1_ci95"]
        lines.append(f"| {name} | {r['macro_f1']:.3f} | {low:.3f}–{high:.3f} "
                     f"| {r['accuracy']:.3f} | {r['per_class']['hate']['f1']:.3f} "
                     f"| {r['false_positive_rate']:.1%} | {r['missed_harm_rate']:.1%} |")
    return "\n".join(lines)


def main() -> None:
    results = load_results()
    if not results:
        raise SystemExit("No results yet.")
    names = [n for n in MAIN if n in results]
    # The best model is chosen on dev, never on test.
    best = max(names, key=lambda n: results[n]["dev"]["macro_f1"])
    shown = names + [n for n in ["marbert_franco"] if n in results]
    comparison(results, shown)
    per_dialect(results, shown)
    mistakes(results, best)
    confusion(results, best)
    if all(f"lodo_{d}" in results for d in DIALECTS):
        cross_dialect(results, best)

    parts = ["# Results", f"Best model, chosen on dev: **{best}**"]
    for split, title in [("dev", "Dev (used for choosing)"), ("test", "Test"),
                         ("external", "External platforms (MPOLD, never trained on)"),
                         ("franco", "Test set rewritten in synthetic Franco"),
                         ("gaming", "Team game-chat set")]:
        if any(split in r for r in results.values()):
            parts += [f"## {title}", table(results, split)]
    parts += ["## Test macro-F1 by dialect",
              "| Model | " + " | ".join(DIALECTS) + " |",
              ]
    rows = ["|---" * (len(DIALECTS) + 1) + "|"]
    for name, data in results.items():
        scores = data["test"]["per_dialect"]
        rows.append(f"| {name} | " + " | ".join(f"{scores[d]['macro_f1']:.3f}"
                                              for d in DIALECTS) + " |")
    parts[-1] += "\n" + "\n".join(rows)
    seeds = [results[n]["test"]["macro_f1"]
             for n in (best, "seed43", "seed44") if n in results]
    if len(seeds) == 3:
        parts += ["## Seed stability",
                  f"Three seeds: mean {np.mean(seeds):.3f}, std {np.std(seeds, ddof=1):.3f}"]
    speed_file = RESULTS_DIR / "speed.json"
    if speed_file.exists():
        speed = json.loads(speed_file.read_text(encoding="utf-8"))
        lines = ["## Speed (one message at a time, median)",
                 "| Model | Size MB | GPU ms | CPU ms | CPU int8 ms |", "|---|---|---|---|---|"]
        for name, entry in speed.items():
            cells = [f"{entry[k]['median_ms']:.1f}" if k in entry else "–"
                     for k in ("gpu", "cpu", "cpu_int8")]
            lines.append(f"| {name} | {entry['size_mb']} | " + " | ".join(cells) + " |")
        parts.append(lines[0] + "\n" + "\n".join(lines[1:]))
    (RESULTS_DIR / "summary.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(f"wrote {RESULTS_DIR / 'summary.md'} and figures/")


if __name__ == "__main__":
    main()
