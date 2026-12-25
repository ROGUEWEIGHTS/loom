# Depends on: __future__, typing, numpy.
# Provides: Tokenizer-agnostic exact character-boundary alignment between arbitrary BPE/SentencePiece/Tiktoken tokenizers for cross-family Loom docking.
"""Tokenizer-agnostic character-boundary alignment for cross-family Loom docking."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np


def token_char_end_map(tok, text: str, token_ids: Sequence[int]) -> dict[int, int]:
    """Map exact cumulative character end-offset -> token index for every clean prefix decode match.

    Works for any BPE, SentencePiece, or Tiktoken tokenizer without requiring fast-tokenizer offset support.
    """
    out: dict[int, int] = {}
    n_txt = len(text)
    for i in range(len(token_ids)):
        dec = tok.decode(list(token_ids[: i + 1]), skip_special_tokens=True)
        if not dec or "\ufffd" in dec:
            continue
        cand = dec
        if not text.startswith(cand) and cand.startswith(" ") and text.startswith(cand[1:]):
            cand = cand[1:]
        c_end = len(cand)
        if 0 < c_end <= n_txt and text[:c_end] == cand:
            out[c_end] = i
    if len(token_ids) > 0:
        out[n_txt] = len(token_ids) - 1
    return out


def align_prompt_tokens_by_char(
    host_cmap: Mapping[str, int] | Mapping[int, int] | None,
    T_h: int,
    donor_cmap: Mapping[str, int] | Mapping[int, int] | None,
    T_d: int,
) -> np.ndarray:
    """Map each donor token j in [0..T_d-1] to the exact or nearest character-end host token index."""
    if T_h <= 0 or T_d <= 0:
        return np.zeros(max(T_d, 0), dtype=np.int64)
    if not host_cmap or not donor_cmap:
        return np.clip(np.round(np.linspace(0, T_h - 1, T_d)).astype(np.int64), 0, T_h - 1)
    hc = {int(k): int(v) for k, v in host_cmap.items()}
    dc = {int(k): int(v) for k, v in donor_cmap.items()}
    hc_chars = sorted(hc.keys())
    if not hc_chars or not dc:
        return np.clip(np.round(np.linspace(0, T_h - 1, T_d)).astype(np.int64), 0, T_h - 1)

    d_tok_to_c: dict[int, int] = {}
    for c_end, t_idx in dc.items():
        if 0 <= t_idx < T_d:
            d_tok_to_c[t_idx] = max(c_end, d_tok_to_c.get(t_idx, -1))
    known_t = sorted(d_tok_to_c.keys())
    if not known_t:
        return np.clip(np.round(np.linspace(0, T_h - 1, T_d)).astype(np.int64), 0, T_h - 1)
    d_chars = np.interp(
        np.arange(T_d, dtype=np.float64),
        np.asarray(known_t, dtype=np.float64),
        np.asarray([d_tok_to_c[t] for t in known_t], dtype=np.float64),
    )

    hc_arr = np.asarray(hc_chars, dtype=np.float64)
    out = np.empty(T_d, dtype=np.int64)
    for j in range(T_d):
        cj = float(d_chars[j])
        ci = int(round(cj))
        if ci in hc:
            out[j] = hc[ci]
        else:
            pos = int(np.argmin(np.abs(hc_arr - cj)))
            out[j] = hc[hc_chars[pos]]
    out[-1] = T_h - 1
    return np.clip(out, 0, T_h - 1)
