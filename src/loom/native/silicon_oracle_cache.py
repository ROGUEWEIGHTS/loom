# Depends on: __future__, dataclasses, datetime, json, math, pathlib, re, time, typing, numpy, loom.native.silicon_alu.
# Provides: Pure-CPU Geometric Self-Awareness, Oracle Escalation & Automatic Memory B Caching Engine (`EpistemicSignal`, `EpistemicPolicy`, `OracleCacheTrace`, `PersistentFactCache`, `assess_epistemic_state`, `first_token_entropy`, `detect_abstention_text`, `run_oracle_cache_query`) for Loom-Core v1.5.
"""Geometric Self-Awareness -> Oracle Escalation -> Automatic Memory B Caching (zero SGD)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Callable, Sequence

import numpy as np

from loom.native.silicon_alu import GeometricConeGate, calibrate_geometric_cone

__all__ = [
    "GeometricConeGate",
    "calibrate_geometric_cone",
    "EpistemicSignal",
    "EpistemicPolicy",
    "OracleCacheTrace",
    "PersistentFactCache",
    "first_token_entropy",
    "detect_abstention_text",
    "assess_epistemic_state",
    "run_oracle_cache_query",
]

_ABSTAIN_RE = re.compile(
    r"\b(?:unknown|not\s+present|not\s+in\s+(?:the\s+)?(?:archive|record|registry|catalog|database|memory|log|bank)|"
    r"no\s+(?:record|entry|data|information)|unavailable|cannot\s+(?:determine|find|verify|answer)|"
    r"missing\s+from|unlisted|not\s+listed|not\s+found|unspecified|n/a)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EpistemicPolicy:
    """Thresholds gating Oracle escalation from v1.5's native Memory B geometry."""

    p_null_threshold: float = 0.55     # escalate when Memory B null-slot prob >= threshold
    m_t_threshold: float = 0.45        # escalate when Memory B retrieval confidence <= threshold
    entropy_threshold: float = 2.4     # secondary uncertainty signal (nats)
    require_fact_cone: bool = True     # require loop-0 fact-lookup cone to prevent false escalation


@dataclass(frozen=True)
class EpistemicSignal:
    """Native Loom-Core v1.5 geometric self-awareness telemetry for one query."""

    fact_cone_active: bool
    fact_cone_score: float
    mem_b_mounted: bool
    mem_b_m_t: float
    mem_b_p_null: float
    entropy_nats: float
    abstained_text: bool
    needs_escalation: bool
    reason: str


@dataclass(frozen=True)
class OracleCacheTrace:
    """End-to-end trace of one self-aware query with optional Oracle escalation & Memory B cache write."""

    prompt: str
    initial_answer: str
    final_answer: str
    epistemic: EpistemicSignal
    escalated: bool
    cached_fact: str | None = None
    encode_ms: float = 0.0
    total_ms: float = 0.0


def first_token_entropy(logits_1d: np.ndarray) -> float:
    """Exact Shannon entropy (in nats) of the first generated token's logit distribution."""
    x = np.asarray(logits_1d, dtype=np.float64)
    if x.size == 0:
        return 0.0
    m = float(np.max(x))
    ex = np.exp(x - m)
    probs = ex / max(float(np.sum(ex)), 1e-12)
    mask = probs > 1e-12
    return float(-np.sum(probs[mask] * np.log(probs[mask])))


def detect_abstention_text(text: str) -> bool:
    """Detect whether v1.5's generated response explicitly abstained."""
    s = text.strip()
    if not s:
        return True
    return bool(_ABSTAIN_RE.search(s[:160]))


def assess_epistemic_state(
    *,
    fact_cone_active: bool,
    fact_cone_score: float,
    mem_b_mounted: bool,
    mem_b_m_t: float,
    mem_b_p_null: float,
    entropy_nats: float,
    generated_text: str,
    policy: EpistemicPolicy = EpistemicPolicy(),
) -> EpistemicSignal:
    """Combine loop-0 Fact Cone + native Memory B (p_null, m_t) + abstention into an escalation decision."""
    abstained = detect_abstention_text(generated_text)
    if policy.require_fact_cone and not fact_cone_active:
        return EpistemicSignal(
            fact_cone_active, round(fact_cone_score, 4), mem_b_mounted,
            round(mem_b_m_t, 4), round(mem_b_p_null, 4), round(entropy_nats, 4),
            abstained, False, "non_fact_local",
        )

    if not mem_b_mounted:
        return EpistemicSignal(
            fact_cone_active, round(fact_cone_score, 4), False,
            0.0, 1.0, round(entropy_nats, 4), abstained, True, "empty_mem_b",
        )

    if mem_b_p_null >= policy.p_null_threshold or mem_b_m_t <= policy.m_t_threshold:
        return EpistemicSignal(
            fact_cone_active, round(fact_cone_score, 4), True,
            round(mem_b_m_t, 4), round(mem_b_p_null, 4), round(entropy_nats, 4),
            abstained, True, "mem_b_null_miss",
        )

    if abstained:
        return EpistemicSignal(
            fact_cone_active, round(fact_cone_score, 4), True,
            round(mem_b_m_t, 4), round(mem_b_p_null, 4), round(entropy_nats, 4),
            True, True, "model_abstained",
        )

    if entropy_nats >= policy.entropy_threshold:
        return EpistemicSignal(
            fact_cone_active, round(fact_cone_score, 4), True,
            round(mem_b_m_t, 4), round(mem_b_p_null, 4), round(entropy_nats, 4),
            False, True, "high_entropy_uncertainty",
        )

    return EpistemicSignal(
        fact_cone_active, round(fact_cone_score, 4), True,
        round(mem_b_m_t, 4), round(mem_b_p_null, 4), round(entropy_nats, 4),
        False, False, "known_in_mem_b",
    )


class PersistentFactCache:
    """Entity-keyed JSONL fact store supporting instant belief revision (upsert) & cold reload."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._records: dict[str, dict[str, str]] = {}
        self._order: list[str] = []
        if path is not None and path.exists():
            self.load(path)

    def __len__(self) -> int:
        return len(self._order)

    def upsert(self, key: str, fact_text: str, *, source: str = "oracle") -> bool:
        """Insert or update a fact for `key` (supports counterfactual belief revision)."""
        k = key.strip()
        txt = fact_text.strip()
        if not k or not txt:
            return False
        existed = k in self._records
        if not existed:
            self._order.append(k)
        self._records[k] = {
            "key": k,
            "fact": txt,
            "source": source,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        if self.path is not None:
            self.save(self.path)
        return not existed

    def all_facts(self) -> list[str]:
        return [self._records[k]["fact"] for k in self._order]

    def get(self, key: str) -> str | None:
        rec = self._records.get(key.strip())
        return rec["fact"] if rec else None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(self._records[k], ensure_ascii=False) for k in self._order]
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def clear(self) -> None:
        self._records.clear()
        self._order.clear()

    def load(self, path: Path) -> int:
        new_records: dict[str, dict[str, str]] = {}
        new_order: list[str] = []
        raw_lines = path.read_text(encoding="utf-8").splitlines()
        for idx, raw_ln in enumerate(raw_lines, 1):
            ln = raw_ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            if not isinstance(obj, dict) or not isinstance(obj.get("key"), str) or not isinstance(obj.get("fact"), str):
                raise ValueError(f"Malformed fact cache JSONL at line {idx}: expected object with string 'key' and 'fact'")
            k, f_txt = obj["key"].strip(), obj["fact"].strip()
            if not k or not f_txt:
                raise ValueError(f"Empty 'key' or 'fact' in fact cache JSONL at line {idx}")
            if k not in new_records:
                new_order.append(k)
            new_records[k] = {**{str(a): str(b) for a, b in obj.items()}, "key": k, "fact": f_txt}
        self._records = new_records
        self._order = new_order
        return len(self._order)


def run_oracle_cache_query(
    prompt: str,
    *,
    local_infer_fn: Callable[[str], dict[str, Any]],
    mount_facts_fn: Callable[[Sequence[str]], float],
    cache: PersistentFactCache,
    oracle_fn: Callable[[str], tuple[str, str] | None] | None = None,
    policy: EpistemicPolicy = EpistemicPolicy(),
) -> OracleCacheTrace:
    """Execute a self-aware query: answer locally if known, else escalate ONCE & cache into Memory B."""
    t0 = time.perf_counter()
    info = local_infer_fn(prompt)
    sig = assess_epistemic_state(
        fact_cone_active=bool(info["fact_cone_active"]),
        fact_cone_score=float(info["fact_cone_score"]),
        mem_b_mounted=bool(info["mem_b_mounted"]),
        mem_b_m_t=float(info["mem_b_m_t"]),
        mem_b_p_null=float(info["mem_b_p_null"]),
        entropy_nats=float(info["entropy_nats"]),
        generated_text=str(info["text"]),
        policy=policy,
    )
    init_ans = str(info["text"])

    if not sig.needs_escalation or oracle_fn is None:
        return OracleCacheTrace(
            prompt=prompt, initial_answer=init_ans, final_answer=init_ans,
            epistemic=sig, escalated=False, total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    fetched = oracle_fn(prompt)
    if fetched is None:
        return OracleCacheTrace(
            prompt=prompt, initial_answer=init_ans, final_answer=init_ans,
            epistemic=sig, escalated=True, cached_fact=None,
            total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    key, fact_text = fetched
    cache.upsert(key, fact_text, source="oracle")
    enc_ms = float(mount_facts_fn(cache.all_facts()))
    # Re-run locally straight out of the newly hot-swapped Memory B bank!
    info2 = local_infer_fn(prompt)
    final_ans = str(info2["text"])
    return OracleCacheTrace(
        prompt=prompt, initial_answer=init_ans, final_answer=final_ans,
        epistemic=sig, escalated=True, cached_fact=fact_text,
        encode_ms=round(enc_ms, 2), total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )
