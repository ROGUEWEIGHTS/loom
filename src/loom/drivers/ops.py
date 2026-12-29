# Depends on: __future__, json, os, pathlib, re, time, typing.
# Provides: Pure-CPU driver alias resolution, speculative decoding mode resolver (`auto`/`mtp`/`draft`/`none`), `<think>` budget/handoff parsing, OpenAI response formatting, and Triple-Gauge/LoopRes/MTP directory inspection.
"""Pure-CPU configuration, inspection, and prompt-budget helpers for GeoQ4Mix LoopRes drivers."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import time
from typing import Any

DEFAULT_HF_ORG = os.environ.get("LOOM_HF_ORG", "RogueWeights")
DEFAULT_SPEC_DRAFT = "nvidia/Qwen3.5-0.8B-Qwen3.8-27B-Draft"
DEFAULT_DRIVER_SYSTEM = (
    "You are a rigorous pure mathematician and AI research scientist specializing in algebra, analysis, "
    "tensor geometry, Lean 4 formal proofs, and ML systems. Be concise, concrete, and mathematically exact."
)
THINK_HANDOFF_TEXT = (
    "\n\nI have finished reasoning. Now I will write the concise, rigorous final answer.\n</think>\n\n"
)

DRIVER_ALIASES: dict[str, str] = {
    "noema_riemann": "Noema-Riemann-27B-GeoQ4Mix",
    "noema-riemann": "Noema-Riemann-27B-GeoQ4Mix",
    "noema_riemann_27b": "Noema-Riemann-27B-GeoQ4Mix",
    "clean5": "Clean-5-27B-GeoQ4Mix",
    "clean-5": "Clean-5-27B-GeoQ4Mix",
    "clean5_27b": "Clean-5-27B-GeoQ4Mix",
}

_THINK_RE = re.compile(r"<think>(.*?)</think>\s*", re.DOTALL)


def resolve_driver_spec(model_spec: str | Path, *, hf_org: str = DEFAULT_HF_ORG) -> tuple[bool, str]:
    """Return `(is_local_dir, resolved_path_or_hf_repo)` for a local directory, alias, or HF repo ID."""
    raw = str(model_spec).strip()
    p = Path(raw).expanduser()
    if p.is_dir():
        return True, str(p.resolve())
    key = raw.lower()
    if key in DRIVER_ALIASES:
        return False, f"{hf_org}/{DRIVER_ALIASES[key]}"
    if "/" in raw and not raw.startswith(("/", ".", "~")):
        return False, raw
    return False, f"{hf_org}/{raw}"


def resolve_spec_config(
    spec_mode: str = "auto",
    *,
    model_dir: str | Path | None = None,
    mtp_dir: str | Path | None = None,
    spec_draft: str | None = None,
    spec_k: int | None = None,
) -> dict[str, Any]:
    """Resolve speculative decoding mode (`auto`, `mtp`, `draft`, `none`) and default `K`."""
    mode = (spec_mode or "auto").strip().lower()
    if mode not in ("auto", "mtp", "draft", "none"):
        raise ValueError(f"Unsupported spec_mode={spec_mode!r}; expected one of auto, mtp, draft, none")

    cand_mtp: Path | None = Path(mtp_dir).expanduser() if mtp_dir else None
    if cand_mtp is None and model_dir is not None:
        sub = Path(model_dir).expanduser() / "mtp_head_geoq4"
        if (sub / "mtp_config.json").is_file():
            cand_mtp = sub

    if mode == "auto":
        if cand_mtp is not None and (cand_mtp / "mtp_config.json").is_file():
            mode = "mtp"
        else:
            mode = "none"

    if mode == "none":
        return {"mode": "none", "k": 0, "mtp_dir": None, "draft": None}
    if mode == "mtp":
        if cand_mtp is None or not (cand_mtp / "mtp_config.json").is_file():
            raise FileNotFoundError(
                "spec_mode='mtp' requested, but no `mtp_head_geoq4/mtp_config.json` was found. "
                "Pass --mtp-dir <path> or use --spec-mode none / draft."
            )
        k = 2 if spec_k is None else max(1, int(spec_k))
        return {"mode": "mtp", "k": k, "mtp_dir": str(cand_mtp), "draft": None}

    k = 3 if spec_k is None else max(1, int(spec_k))
    return {"mode": "draft", "k": k, "mtp_dir": None, "draft": spec_draft or DEFAULT_SPEC_DRAFT}


def split_thinking(text: str) -> tuple[str, str]:
    """Split `<think>...</think>` reasoning from the visible answer."""
    raw = text or ""
    m = _THINK_RE.search(raw)
    if m:
        return m.group(1).strip(), (raw[: m.start()] + raw[m.end() :]).strip()
    if "</think>" in raw:
        left, right = raw.split("</think>", 1)
        return left.replace("<think>", "").strip(), right.strip()
    return "", raw.strip()


def build_think_handoff(prompt_with_think: str, phase1_text: str) -> str:
    """Append the standard `</think>` handoff when phase-1 reasoning hit `think_budget`."""
    return f"{prompt_with_think}{phase1_text}{THINK_HANDOFF_TEXT}"


def inspect_driver_dir(model_dir: str | Path) -> dict[str, Any]:
    """Pure-CPU inspection of a GeoQ4Mix / LoopRes / MTP driver directory."""
    mdir = Path(model_dir).expanduser()
    if not mdir.is_dir():
        raise FileNotFoundError(f"Driver directory not found: {mdir}")
    cfg_path = mdir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    tc = cfg.get("text_config", {})
    forge = cfg.get("loom_geo_forge", {})
    qcfg = cfg.get("quantization") or cfg.get("quantization_config") or {}

    bits_counts: dict[str, int] = {}
    for k, v in qcfg.items():
        if isinstance(v, dict) and "bits" in v:
            bk = f"Q{v['bits']}"
            bits_counts[bk] = bits_counts.get(bk, 0) + 1

    loop_cfg_p = mdir / "loopres_adapter" / "adapter_config.json"
    loop_sf_p = mdir / "loopres_adapter" / "adapter.safetensors"
    loop_info: dict[str, Any] | None = None
    if loop_cfg_p.is_file() and loop_sf_p.is_file():
        lcfg = json.loads(loop_cfg_p.read_text(encoding="utf-8"))
        ls, le = int(lcfg.get("loop_start", 16)), int(lcfg.get("loop_end", 48))
        r_loops = int(lcfg.get("num_loops", 2))
        base_layers = int(tc.get("num_hidden_layers", 64))
        loop_info = {
            "num_loops": r_loops,
            "loop_start": ls,
            "loop_end": le,
            "effective_layers": base_layers + max(0, r_loops - 1) * (le - ls),
            "size_mb": round(loop_sf_p.stat().st_size / 1e6, 2),
        }

    mtp_cfg_p = mdir / "mtp_head_geoq4" / "mtp_config.json"
    mtp_info: dict[str, Any] | None = None
    if mtp_cfg_p.is_file():
        mcfg = json.loads(mtp_cfg_p.read_text(encoding="utf-8"))
        mtp_info = {
            "format": mcfg.get("format"),
            "total_mb": mcfg.get("total_mb"),
            "block_hadamard_size": mcfg.get("architecture", {}).get("block_hadamard_size"),
            "parity_gate_f64": mcfg.get("parity_gate_f64"),
        }

    sf_bytes = sum(p.stat().st_size for p in mdir.glob("model*.safetensors"))
    audit_p = mdir / "merge_audit.json"
    audit_summary: dict[str, Any] | None = None
    if audit_p.is_file():
        aud = json.loads(audit_p.read_text(encoding="utf-8"))
        audit_summary = {
            k: v for k, v in aud.items() if k != "tensors"
        }

    return {
        "dir": str(mdir),
        "model_type": cfg.get("model_type"),
        "base_layers": tc.get("num_hidden_layers"),
        "hidden_size": tc.get("hidden_size"),
        "vocab_size": tc.get("vocab_size"),
        "weights_gb": round(sf_bytes / 1e9, 3),
        "default_quant": {"bits": qcfg.get("bits"), "group_size": qcfg.get("group_size"), "mode": qcfg.get("mode")},
        "quant_overrides_by_bits": bits_counts,
        "loom_geo_forge": forge or None,
        "loopres": loop_info,
        "mtp_head": mtp_info,
        "merge_audit": audit_summary,
    }


def format_openai_chat_response(
    *,
    model_id: str,
    answer: str,
    thinking: str = "",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an OpenAI `/v1/chat/completions`-compatible response payload."""
    msg: dict[str, Any] = {"role": "assistant", "content": answer}
    if thinking:
        msg["reasoning_content"] = thinking
    payload: dict[str, Any] = {
        "id": f"chatcmpl-loom-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "total_tokens": int(prompt_tokens) + int(completion_tokens),
        },
    }
    if extra_meta:
        payload["loom_meta"] = extra_meta
    return payload
