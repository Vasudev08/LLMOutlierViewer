"""[Track 1] Build the probe set: calibration + evaluation splits.

Spec (the token sets of the data contract; see contract.py):
  * Source: NeelNanda/pile-10k (a Pile sample, Pythia's training distribution).
  * Tokenize with the Pythia tokenizer (identical for all sizes and steps). No BOS.
  * Pick N_CALIB + N_EVAL documents at random among those with >= SEQ_LEN tokens and
    take one window per document at a random offset, so position 0 is an arbitrary
    token rather than a document start. This separates position effects from token
    effects, and matches Pythia's training, where documents were packed end to end.
  * The first N_DISPLAY eval sequences are the token-view text: chosen among the
    sampled windows from prose sources whose first DISPLAY_LEN tokens read as prose.
  * Saved with probe_io.save_probe(); provenance and token-position counts go to
    probe_meta.json next to it.
"""

from __future__ import annotations

import json

import numpy as np

from . import contract as C
from .probe_io import CALIB, EVAL, PROBE_PATH, ProbeSet

DATASET = "NeelNanda/pile-10k"
PROSE_SOURCES = frozenset({"Wikipedia (en)", "Pile-CC", "OpenWebText2"})
COMMON_TOKENS = ("\n", ",", " the", ".")
META_PATH = PROBE_PATH.with_name("probe_meta.json")
ENGLISH_FUNCTION_WORDS = frozenset(
    "the of and to a in is that for it with as was on be by are this at from or an "
    "we you he she they have has had not but his her their which were will can".split()
)


def looks_like_prose(text: str) -> bool:
    """Cheap filter for display text: English sentences, not code, tables, or lists."""
    if len(text) < 200:
        return False
    letters = sum(ch.isalpha() for ch in text) / len(text)
    digits = sum(ch.isdigit() for ch in text) / len(text)
    codey = any(s in text for s in ("{", "}", "\\", "http", "</", "==", "|"))
    words = [w.strip(".,;:!?\"'()").lower() for w in text.split()]
    english = sum(w in ENGLISH_FUNCTION_WORDS for w in words) / max(len(words), 1)
    lines = [ln for ln in text.split("\n") if ln.strip()]
    mean_line = sum(len(ln) for ln in lines) / max(len(lines), 1)
    return letters >= 0.7 and digits <= 0.03 and not codey and english >= 0.2 and mean_line >= 60


def sample_windows(
    docs: list[list[int]], n: int, seq_len: int, rng: np.random.Generator
) -> list[tuple[int, int]]:
    """(doc index, start offset) for n random documents with at least seq_len tokens."""
    picked = []
    for i in rng.permutation(len(docs)):
        if len(docs[i]) >= seq_len:
            start = int(rng.integers(0, len(docs[i]) - seq_len + 1))
            picked.append((int(i), start))
            if len(picked) == n:
                return picked
    raise ValueError(f"only {len(picked)} documents have >= {seq_len} tokens; need {n}")


def assign_splits(
    is_display: list[bool], n_calib: int, n_display: int, rng: np.random.Generator
) -> tuple[list[int], list[int]]:
    """Return (eval rows, calib rows); eval starts with n_display display-quality rows."""
    candidates = [i for i, ok in enumerate(is_display) if ok]
    if len(candidates) < n_display:
        raise ValueError(
            f"only {len(candidates)} sampled windows look like prose; need {n_display}. "
            "Try another --seed."
        )
    display = [int(i) for i in rng.choice(candidates, size=n_display, replace=False)]
    rest = [i for i in rng.permutation(len(is_display)).tolist() if i not in display]
    return display + rest[n_calib:], rest[:n_calib]


def position_counts(eval_ids: np.ndarray, tokenizer) -> dict[str, dict[str, int]]:
    """How often common tokens appear at position 0 vs later (position effects check)."""
    out = {}
    for text in COMMON_TOKENS:
        ids = tokenizer(text)["input_ids"]
        if len(ids) != 1:
            continue
        hits = eval_ids == ids[0]
        out[repr(text)] = {"pos0": int(hits[:, 0].sum()), "later": int(hits[:, 1:].sum())}
    return out


def build_probe_set(model_key: str, seed: int = 0) -> ProbeSet:
    from datasets import load_dataset

    from .checkpoints import HF_CACHE, load_tokenizer

    tokenizer = load_tokenizer(model_key)
    ds = load_dataset(DATASET, split="train", cache_dir=HF_CACHE)
    sources = [m["pile_set_name"] for m in list(ds["meta"])]
    docs = tokenizer(list(ds["text"]))["input_ids"]
    rng = np.random.default_rng(seed)

    n_total = C.N_CALIB + C.N_EVAL
    windows = sample_windows(docs, n_total, C.SEQ_LEN, rng)
    input_ids = np.array([docs[d][s : s + C.SEQ_LEN] for d, s in windows], dtype=np.int32)
    is_display = [
        sources[d] in PROSE_SOURCES and looks_like_prose(tokenizer.decode(row[: C.DISPLAY_LEN]))
        for (d, _), row in zip(windows, input_ids, strict=True)
    ]
    eval_rows, calib_rows = assign_splits(is_display, C.N_CALIB, C.N_DISPLAY, rng)

    order = eval_rows + calib_rows
    probe = ProbeSet(
        input_ids=input_ids[order],
        split=np.array([EVAL] * len(eval_rows) + [CALIB] * len(calib_rows), dtype=np.int8),
        doc_index=np.array([windows[r][0] for r in order], dtype=np.int32),
    )

    eval_sources = [sources[d] for d in probe.doc_index[probe.split == EVAL]]
    meta = {
        "dataset": DATASET,
        "model_tokenizer": model_key,
        "seed": seed,
        "n_calib": C.N_CALIB,
        "n_eval": C.N_EVAL,
        "seq_len": C.SEQ_LEN,
        "eligible_documents": sum(len(d) >= C.SEQ_LEN for d in docs),
        "eval_sources": dict(sorted(_count(eval_sources).items(), key=lambda kv: -kv[1])),
        "display_sources": eval_sources[: C.N_DISPLAY],
        "position_counts": position_counts(probe.eval, tokenizer),
    }
    META_PATH.parent.mkdir(parents=True, exist_ok=True)
    META_PATH.write_text(json.dumps(meta, indent=2))
    _report(meta, probe, tokenizer)
    return probe


def _count(items: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return out


def _report(meta: dict, probe: ProbeSet, tokenizer) -> None:
    print(f"{meta['eligible_documents']} of 10000 documents have >= {meta['seq_len']} tokens")
    print("eval sources:", ", ".join(f"{k} {v}" for k, v in meta["eval_sources"].items()))
    print("common tokens at position 0 vs later (eval split):")
    for tok, c in meta["position_counts"].items():
        print(f"  {tok:8s} pos0 {c['pos0']:4d}   later {c['later']:6d}")
    print("display text starts:")
    for row in probe.eval[: C.N_DISPLAY]:
        print("  |", tokenizer.decode(row[:24]).replace("\n", "⏎")[:90])
