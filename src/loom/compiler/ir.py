# Depends on: __future__, dataclasses, hashlib, json, pathlib, typing, numpy.
# Provides: Pure-CPU Universal Behavioral Knowledge Compiler IR (`IR_SCHEMA_VERSION`, `BindingPair`, `compute_intervention_effect`, `compute_2x2_binding`, `compute_centered_binding_matrix`, `verify_prefix_cut_stability`, `ir_sha256`, `save_knowledge_ir`, `load_knowledge_ir`, `summarize_knowledge_ir`) enabling tokenizer-free knowledge transfer across arbitrary LLM families.
"""Tokenizer-agnostic Behavioral Knowledge IR (R_D, B_D, K_D invariants and reversible-byte schema)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

IR_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class BindingPair:
    """One 2x2 competing-concept pair (2 contexts x 2 matched answers) with train and sealed eval views."""

    pair_id: str
    domain: str
    y1: str
    y2: str
    train_x1: tuple[str, ...]
    train_x2: tuple[str, ...]
    eval_x1: str
    eval_x2: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["train_x1"] = list(self.train_x1)
        d["train_x2"] = list(self.train_x2)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BindingPair:
        return cls(
            pair_id=str(data["pair_id"]),
            domain=str(data["domain"]),
            y1=str(data["y1"]),
            y2=str(data["y2"]),
            train_x1=tuple(str(s) for s in data["train_x1"]),
            train_x2=tuple(str(s) for s in data["train_x2"]),
            eval_x1=str(data["eval_x1"]),
            eval_x2=str(data["eval_x2"]),
        )


def compute_intervention_effect(lp_plus: float, lp_minus: float) -> float:
    """Causal donor intervention lift R_D(x, y) = log P_{D+}(y|x) - log P_{D-}(y|x)."""
    return float(lp_plus) - float(lp_minus)


def compute_2x2_binding(r11: float, r12: float, r21: float, r22: float) -> float:
    """2x2 intervention log-odds cross-difference B_D = R11 - R12 - R21 + R22 (cancels u(x) + v(y) identically)."""
    return float(r11) - float(r12) - float(r21) + float(r22)


def compute_centered_binding_matrix(r_mat: np.ndarray) -> np.ndarray:
    """Doubly-centered behavioral binding matrix K_D = H_n R_D H_m cancelling all row/column additive biases."""
    arr = np.asarray(r_mat, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {arr.shape}")
    return arr - arr.mean(axis=1, keepdims=True) - arr.mean(axis=0, keepdims=True) + arr.mean()


def verify_prefix_cut_stability(
    encode_fn: Callable[[str], Sequence[int]],
    context: str,
    continuation: str,
) -> tuple[bool, list[int], list[int]]:
    """Verify exact prefix stability: encode(context) is a strict prefix of encode(context + continuation)."""
    ctx_ids = list(encode_fn(context))
    full_ids = list(encode_fn(context + continuation))
    ok = len(ctx_ids) > 0 and len(full_ids) > len(ctx_ids) and full_ids[: len(ctx_ids)] == ctx_ids
    cont_ids = full_ids[len(ctx_ids) :] if ok else []
    return ok, ctx_ids, cont_ids


def ir_sha256(payload: Any) -> str:
    """Deterministic SHA-256 content hash for Behavioral Knowledge IR records."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def save_knowledge_ir(path: Path | str, payload: dict[str, Any]) -> dict[str, Any]:
    """Save a portable Behavioral Knowledge IR JSON file with deterministic `ir_sha256` stamp."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    doc = dict(payload)
    doc.setdefault("schema_version", IR_SCHEMA_VERSION)
    doc.pop("ir_sha256", None)
    doc["ir_sha256"] = ir_sha256(doc)
    out_p.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"path": str(out_p), "ir_sha256": doc["ir_sha256"], "size_bytes": int(out_p.stat().st_size)}


def load_knowledge_ir(path: Path | str, *, verify_sha: bool = True) -> dict[str, Any]:
    """Load and optionally SHA-256 verify a Behavioral Knowledge IR JSON document."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("domains"), dict):
        raise ValueError(f"Invalid Knowledge IR structure in {path}: expected JSON object with 'domains' dict")
    if verify_sha:
        if "ir_sha256" not in doc or not isinstance(doc["ir_sha256"], str):
            raise ValueError(f"Missing required 'ir_sha256' in {path} (pass verify_sha=False to load unsigned IR)")
        recorded = str(doc["ir_sha256"])
        check = dict(doc)
        check.pop("ir_sha256", None)
        actual = ir_sha256(check)
        if actual != recorded:
            raise ValueError(f"IR SHA-256 mismatch in {path}: expected {recorded}, got {actual}")
    return doc


def summarize_knowledge_ir(doc: dict[str, Any]) -> dict[str, Any]:
    """Summarize domains, pair counts, and positive teacher binding rate of a Knowledge IR document."""
    domains: dict[str, Any] = {}
    raw_doms = doc.get("domains", {})
    for dname, rows in raw_doms.items():
        eval_b = [float(r["views"]["eval"]["b_d"]) for r in rows if "eval" in r.get("views", {})]
        pos = sum(1 for v in eval_b if v > 0.0)
        domains[dname] = {
            "n_pairs": len(rows),
            "eval_positive_binding": pos,
            "eval_median_bd": round(float(np.median(eval_b)), 4) if eval_b else 0.0,
        }
    return {
        "schema_version": doc.get("schema_version", IR_SCHEMA_VERSION),
        "donor": doc.get("donor", "unknown"),
        "mechanism": doc.get("mechanism", "complete_span_intervention"),
        "n_domains": len(domains),
        "domains": domains,
    }
