"""Tokenizer and the public text used for calibration and for scoring."""

import os

import numpy as np
import requests
from tokenizers import Tokenizer

from remote import repo_url

CORPUS = "https://huggingface.co/datasets/AtomicChat/calib-corpora/resolve/main/"
EVAL_TEXT = "eval/neutral/eval_neutral.txt"
CALIB_TEXT = "builds/inkling2-mini-moe/calib_train.txt"


def _download(url: str, path: str) -> str:
    if not os.path.exists(path):
        r = requests.get(url, headers={"User-Agent": "curl"}, timeout=300)
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)
    return path


def tokenizer(work: str) -> Tokenizer:
    return Tokenizer.from_file(_download(repo_url("tokenizer.json"), os.path.join(work, "tokenizer.json")))


def tokens(work: str, which: str) -> np.ndarray:
    """Token ids of one corpus file, cached next to it."""
    rel = {"eval": EVAL_TEXT, "calib": CALIB_TEXT}[which]
    path = os.path.join(work, os.path.basename(rel))
    cache = path + ".tokens.npy"
    if not os.path.exists(cache):
        text = open(_download(CORPUS + rel, path), encoding="utf-8").read()
        ids = tokenizer(work).encode(text, add_special_tokens=False).ids
        np.save(cache, np.array(ids, dtype=np.int32))
    return np.load(cache)


def eval_chunks(work: str, n_chunks: int, n_ctx: int = 4096) -> np.ndarray:
    """The first chunks of the eval text, cut the way llama-perplexity cuts them."""
    ids = tokens(work, "eval")
    return ids[: n_chunks * n_ctx].reshape(n_chunks, n_ctx)


def calib_chunks(work: str, n_chunks: int, n_ctx: int = 1024, seed: int = 0) -> np.ndarray:
    """Chunks spread evenly over the calibration text."""
    ids = tokens(work, "calib")
    total = len(ids) // n_ctx
    pick = np.random.default_rng(seed).choice(total, size=min(n_chunks, total), replace=False)
    return np.stack([ids[i * n_ctx : (i + 1) * n_ctx] for i in sorted(pick)])
