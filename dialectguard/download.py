"""Download the datasets and pretrained models.   Owner: Khaled

    python -m dialectguard.download data
    python -m dialectguard.download models [marbert arabert camelbert]

Files that already exist are skipped, so it is safe to rerun after a lost
connection. Dataset licences are listed in docs/DATA.md.
"""
import sys
import urllib.request

from .config import RAW_DIR, TRANSFORMERS

# Short names for the long dataset addresses.
_OSACT = "https://alt.qcri.org/resources/OSACT2022/OSACT2022-sharedTask-"
_EGY = ("https://huggingface.co/datasets/IbrahimAmin/egyptian-arabic-hate-speech/"
        "resolve/main/data/")
_HSAB = "https://github.com/Hala-Mulki/"
_MPOLD = ("https://github.com/shammur/Arabic-Offensive-Multi-Platform-SocialMedia-"
          "Comment-Dataset/raw/refs/heads/master/data/")

# File name on our disk -> where to download it from.
FILES = {
    "osact_train.txt": _OSACT + "train.txt",
    "osact_dev.txt": _OSACT + "dev.txt",
    "osact_test.txt": _OSACT + "test-tweets.txt",
    "osact_test_offensive.txt": _OSACT + "test-taskA-gold-labels.txt",
    "osact_test_hate.txt": _OSACT + "test-taskB-gold-labels.txt",
    "egyptian_train.parquet": _EGY + "train-00000-of-00001.parquet",
    "egyptian_test.parquet": _EGY + "test-00000-of-00001.parquet",
    "lhsab.tsv": _HSAB + "L-HSAB-First-Arabic-Levantine-HateSpeech-Dataset/"
                         "raw/refs/heads/master/Dataset/L-HSAB",
    "thsab.xlsx": _HSAB + "T-HSAB-A-Tunisian-Hate-Speech-and-Abusive-Dataset/"
                          "raw/refs/heads/master/T-HSAB%20Corpus/T-HSAB.xlsx",
    "mpold.xlsx": _MPOLD + "Arabic_offensive_comment_detection_annotation_4000_selected.xlsx",
}

# Only the files PyTorch needs; the repos also hold TensorFlow/Flax copies.
_MODEL_FILES = ["config.json", "vocab.txt", "tokenizer.json",
                "tokenizer_config.json", "special_tokens_map.json"]
_WEIGHTS = {"marbert": "pytorch_model.bin", "arabert": "model.safetensors",
            "camelbert": "pytorch_model.bin"}


# Fetch the raw datasets into data/raw/.
def download_data() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    failed = []
    for name, url in FILES.items():
        target = RAW_DIR / name
        # Already downloaded: skip it, so a rerun only fetches what is missing.
        if target.exists() and target.stat().st_size > 0:
            print(f"have     {name}")
            continue
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "dialectguard"})
            with urllib.request.urlopen(request, timeout=90) as response:
                body = response.read()
            # Some sites answer with an error page instead of the file; do not save that.
            if body.lstrip()[:15].lower().startswith((b"<!doctype html", b"<html")):
                raise ValueError("got a web page instead of the data file")
            target.write_bytes(body)
            print(f"got      {name}  ({len(body) / 1024:.0f} KB)")
        except Exception as error:  # report all failures at the end
            failed.append(name)
            print(f"FAILED   {name}: {error}")
    if failed:
        raise SystemExit(f"{len(failed)} file(s) failed: {', '.join(failed)}")


# Fetch the pretrained Arabic BERT models from Hugging Face.
def download_models(names) -> None:
    from huggingface_hub import snapshot_download

    for name in names or list(TRANSFORMERS):
        path = snapshot_download(TRANSFORMERS[name],
                                 allow_patterns=_MODEL_FILES + [_WEIGHTS[name]])
        print(f"got      {name} -> {path}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "data"
    if what == "data":
        download_data()
    elif what == "models":
        download_models(sys.argv[2:])
    else:
        raise SystemExit(__doc__)
