"""Run every experiment in the report.   Owner: Adel

    python -m dialectguard.experiments            everything (finished runs are skipped)
    python -m dialectguard.experiments --force    start again

Choices between models are made on the DEV split only.
"""
import argparse
import json
import subprocess
import sys

from .config import DIALECTS, RESULTS_DIR, TRANSFORMERS


# The dev score of a finished run, read from its result file.
def dev_f1(name: str) -> float:
    path = RESULTS_DIR / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))["dev"]["macro_f1"]


# Start one training run, unless its result file already exists.
def run(name: str, arguments: list[str], force: bool) -> None:
    if (RESULTS_DIR / f"{name}.json").exists() and not force:
        print(f"== {name}: already done")
        return
    print(f"== {name}", flush=True)
    # A fresh process per run frees all GPU memory between experiments.
    subprocess.run([sys.executable, "-m", "dialectguard.train", "--name", name, *arguments],
                   check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--batch", default="32")
    args = parser.parse_args()
    common = ["--batch", args.batch]

    # The baselines come first.
    if args.force or not (RESULTS_DIR / "svm.json").exists():
        subprocess.run([sys.executable, "-m", "dialectguard.baselines"], check=True)

    # 1. Which pretrained model?
    for model in TRANSFORMERS:
        run(model, ["--model", model, *common], args.force)
    best = max(TRANSFORMERS, key=dev_f1)
    print(f"best encoder on dev: {best}")
    base = ["--model", best, *common]
    (RESULTS_DIR / "best_encoder.txt").write_text(best, encoding="utf-8")

    # 2. What helps? Change one thing at a time.
    run("loss_plain", [*base, "--loss", "plain"], args.force)
    run("loss_focal", [*base, "--loss", "focal"], args.force)
    run("multitask", [*base, "--multitask"], args.force)
    run("augment", [*base, "--augment"], args.force)
    subprocess.run([sys.executable, "-m", "dialectguard.franco"], check=True)
    run("marbert_franco", ["--model", "marbert", "--franco", *common], args.force)

    # 3. Does it transfer to a dialect it never saw?
    for dialect in DIALECTS:
        run(f"lodo_{dialect}", [*base, "--leave-out", dialect], args.force)

    # 4. How much do the scores move with the random seed?
    for seed in (43, 44):
        run(f"seed{seed}", [*base, "--seed", str(seed)], args.force)

    # 5. A smaller, faster model, with and without a teacher.
    run("small", [*base, "--layers", "4"], args.force)
    run("small_distilled", [*base, "--layers", "4", "--teacher", best], args.force)

    # Time the models, then build the tables and figures.
    subprocess.run([sys.executable, "-m", "dialectguard.speed", best, "small_distilled",
                    "svm", "logreg"], check=True)
    subprocess.run([sys.executable, "-m", "dialectguard.summarize"], check=True)


if __name__ == "__main__":
    main()
