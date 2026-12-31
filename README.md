# DialectGuard

Explainable hate speech and toxicity detection for Arabic dialects, aimed at
protecting young users in social media and game chat. AIE241 (Natural Language
Processing) course project.

Each message is labelled **clean**, **offensive** or **hate**, and the demo shows
which words drove the decision.

> **Content warning:** the word list, test messages and examples contain
> offensive and hateful language. It is there to build and test a filter against it.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AdelAd8l/DialectGuard/blob/main/notebooks/colab.ipynb)

## Team

| Owner | Part | Files |
|---|---|---|
| Adel | Models | `train.py`, `models.py`, `baselines.py`, `explain.py`, `experiments.py`, `speed.py` |
| Khaled | Data | `download.py`, `preprocess.py`, `build_dataset.py`, `augment.py`, `franco.py`, `docs/DATA.md` |
| Abdallah | Evaluation and demo | `metrics.py`, `evaluate.py`, `summarize.py`, `blocklist.py`, `decision.py`, `app/app.py`, `start_website.bat` |
| All three | Shared | `config.py`, `gaming.py`, `walkthrough.py`, `__init__.py`, the notebook, `requirements.txt`, this README |

## Pipeline

```
5 public datasets
   -> cleaning (preprocess.py): Arabic normalisation, elongation, emoji, Franco-Arabic
   -> one benchmark, duplicates and train/test overlap removed (build_dataset.py)
   -> TF-IDF baselines  |  fine-tuned Arabic BERT (MARBERTv2, AraBERT, CAMeLBERT)
   -> evaluation: macro-F1, per dialect, unseen dialect, unseen platform, Franco, game chat
   -> web demo: label, highlighted words, word list, "ask a human" when unsure
```

**Representation:** the baselines use TF-IDF word 1-2 grams and character 2-5
grams. The transformers use each model's own subword tokenizer (at most 96 tokens)
and classify from the `[CLS]` vector.

## Setup

Tested on Windows 11 with Python 3.11 and an NVIDIA RTX 4060 (8 GB).
Without an NVIDIA GPU, use the Colab notebook above.

```powershell
git clone https://github.com/AdelAd8l/DialectGuard.git
```

```powershell
cd DialectGuard
```

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

If Windows says that running scripts is disabled, run this line, then activate
again. It only affects the current window.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Upgrade `pip` first. The old version that comes with Python 3.11.0 fails to
install `torch`.

```powershell
python -m pip install --upgrade pip
```

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

```powershell
pip install -r requirements.txt
```

## Dataset access

The datasets are **not** stored in this repository: their authors distribute them,
some without a redistribution licence, and they contain real offensive posts.
This command downloads them from their original sources:

```powershell
python -m dialectguard.download data
```

Sources, licences and limits are in [docs/DATA.md](docs/DATA.md). The pretrained
models download from Hugging Face the first time they are used.

## Quick start: build the data, train, open the demo

Run these in order. Training the transformer takes about 5 minutes on an RTX 4060.

```powershell
python -m dialectguard.build_dataset
```

```powershell
python -m dialectguard.franco
```

```powershell
python -m dialectguard.baselines
```

```powershell
python -m dialectguard.train --model marbert --name marbert_franco --franco
```

```powershell
python app/app.py
```

On Windows, `start_website.bat` starts the demo with a double-click.

## Expected outputs

| Step | What you should see |
|---|---|
| `download data` | ten files saved in `data/raw/` |
| `build_dataset` | `train.csv` 23,697 messages, `dev.csv` 3,053, `test.csv` 5,343, `external.csv` 3,995, `gaming.csv` 196 |
| `baselines` | `logreg: test macro-F1` about 0.776, `svm` about 0.758 |
| `train ... --franco` | three epochs, then `marbert_franco: test macro-F1` about 0.845 |
| `app/app.py` | a local address, `http://127.0.0.1:7860` |

Scores can differ in the third decimal on other hardware.

Messages to try in the demo, with the output of `marbert_franco`:

| Message | Meaning | Output |
|---|---|---|
| `صباح الخير يا شباب` | good morning everyone | clean |
| `gg wp ya regala` | good game, well played, guys | clean |
| `يا حمار` | you donkey | offensive |
| `enta ghaby awy` | you are very stupid (Franco-Arabic) | offensive |
| `البنات مكانهم المطبخ مش اللعبة` | girls belong in the kitchen, not the game | hate |

## Follow one message through the system

After the quick start, this prints every stage for one message: cleaning, tokens,
tensor shapes, probabilities, decision, the words that drove it, the baseline's
features and macro-F1 worked out by hand.

```powershell
python -m dialectguard.walkthrough
```

For the default message `@Player2 enta 7maaaar awy!!!! http://clip.gg/x` you should
see it cleaned to `انت حمار قوي!!`, read as 7 tokens, and judged **offensive** with a
probability of about 0.99. Use `--text "..."` to try your own message.

## Run every experiment

```powershell
python -m dialectguard.experiments --force
```

This trains every model, measures speed and redraws the tables and figures. It
takes much longer than the quick start. Without `--force`, runs that already have
a file in `results/` are skipped.

## Model configurations

| Name | Pretrained model |
|---|---|
| `marbert` | `UBC-NLP/MARBERTv2` |
| `arabert` | `aubmindlab/bert-base-arabertv02-twitter` |
| `camelbert` | `CAMeL-Lab/bert-base-arabic-camelbert-da` |

Shared settings: 3 epochs, batch size 32, AdamW with learning rate 2e-5 and weight
decay 0.01, linear schedule with 10% warm-up, gradient clipping at 1.0, maximum
length 96, class-weighted cross-entropy, bfloat16 mixed precision, seed 42. The
epoch with the best development macro-F1 is kept.

| Variant | Change (option of `dialectguard.train`) |
|---|---|
| `loss_plain`, `loss_focal` | `--loss plain`, `--loss focal` |
| `multitask` | `--multitask`: also predicts the dialect |
| `augment` | `--augment`: adds chat-style copies |
| `marbert_franco` | `--franco`: adds Franco-Arabic copies |
| `lodo_<dialect>` | `--leave-out <dialect>`: that dialect is hidden in training |
| `seed43`, `seed44` | `--seed 43`, `--seed 44` |
| `small`, `small_distilled` | `--layers 4`, and with `--teacher marbert` |

The baselines are logistic regression and a linear SVM. Their regularisation
strength is chosen on the development set.

## Results

| Model | Test macro-F1 | Game-chat macro-F1 |
|---|---|---|
| Logistic regression | 0.776 | 0.702 |
| Linear SVM | 0.758 | 0.710 |
| CAMeLBERT-DA | 0.816 | 0.784 |
| AraBERT Twitter | 0.832 | 0.784 |
| MARBERTv2 | 0.843 | 0.769 |
| MARBERTv2 + Franco | 0.845 | 0.822 |

All scores and breakdowns are in [results/summary.md](results/summary.md).

![Model comparison](results/figures/model_comparison.png)

The game-chat set is 196 invented messages with one set of labels
([gaming_test/](gaming_test/)). It is a small check, not evidence about real
players.

## Repository layout

| Path | Content |
|---|---|
| `dialectguard/download.py`, `preprocess.py`, `build_dataset.py`, `franco.py`, `augment.py` | Data |
| `dialectguard/models.py`, `train.py`, `experiments.py`, `speed.py` | Models and training |
| `dialectguard/baselines.py`, `metrics.py`, `evaluate.py`, `explain.py`, `summarize.py` | Evaluation and explanations |
| `dialectguard/blocklist.py`, `gaming.py`, `config.py` | Word list, game-chat labelling, shared settings |
| `app/app.py` | Web demo |
| `dialectguard/walkthrough.py`, `decision.py` | One message stage by stage, and the decision rule |
| `notebooks/colab.ipynb` | The quick start on Google Colab |
| `gaming_test/` | Game-chat test set and labelling guide |
| `results/` | Scores and figures |

## Limits

A research demo. It misses sarcasm and coded abuse, sometimes flags harmless
banter, was trained on social media rather than game chat, and judges one message
at a time. A person should make any decision that affects a player.
