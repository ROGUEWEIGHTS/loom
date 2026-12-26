# Depends on: __future__, dataclasses, json, pathlib, time, typing, uuid, numpy, loom.runtime.{auto_pager,pager}.
# Provides: OpenAI-compatible chat/SSE wire protocol helpers (`ChatRequest`, `parse_chat_request`, `format_chat_prompt`, `build_completion_response`, `format_sse_chunk`) and pure-CPU `MockLoomBackend` wired to real `CartridgePager` for zero-GPU dry-runs and testing.
"""OpenAI-compatible wire protocol helpers and pure-CPU MockLoomBackend for `loom serve`."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Iterator, Mapping, Sequence
import uuid

import numpy as np

from loom.runtime.auto_pager import AutoPagingController, PageEvent
from loom.runtime.pager import CartridgeEntry, CartridgeLibraryIndex, CartridgePager

SSE_DONE = b"data: [DONE]\n\n"


@dataclass(frozen=True)
class ChatRequest:
    """Validated OpenAI `/v1/chat/completions` request plus optional Loom overrides."""

    model: str
    messages: tuple[dict[str, str], ...]
    stream: bool = False
    max_tokens: int = 128
    stop: tuple[str, ...] = ()
    auto_page: bool | None = None
    mount_domains: tuple[str, ...] | None = None


def parse_chat_request(body: bytes, *, default_model: str = "loom-qwen4-lite") -> ChatRequest:
    """Parse and validate an OpenAI `/v1/chat/completions` JSON payload."""
    try:
        raw = json.loads(body.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid JSON payload: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ValueError("Request body must be a JSON object.")
    msgs_raw = raw.get("messages")
    if not isinstance(msgs_raw, list) or not msgs_raw:
        raise ValueError("Field 'messages' must be a non-empty list of {role, content} objects.")
    msgs: list[dict[str, str]] = []
    for item in msgs_raw:
        if not isinstance(item, Mapping) or "role" not in item or "content" not in item:
            raise ValueError("Each message must contain 'role' and 'content'.")
        content = item["content"]
        if isinstance(content, list):
            content = "".join(str(p.get("text", "")) for p in content if isinstance(p, Mapping))
        msgs.append({"role": str(item["role"]), "content": str(content)})

    stop_raw = raw.get("stop")
    if stop_raw is None:
        stop: tuple[str, ...] = ()
    elif isinstance(stop_raw, str):
        stop = (stop_raw,)
    elif isinstance(stop_raw, list):
        stop = tuple(str(s) for s in stop_raw if s)
    else:
        raise ValueError("Field 'stop' must be a string or list of strings.")

    loom_ext = raw.get("loom") if isinstance(raw.get("loom"), Mapping) else {}
    auto_page = bool(loom_ext["auto_page"]) if "auto_page" in loom_ext else None
    mount_raw = loom_ext.get("mount")
    mount_domains = tuple(str(d) for d in mount_raw) if isinstance(mount_raw, list) else None

    return ChatRequest(
        model=str(raw.get("model") or default_model),
        messages=tuple(msgs),
        stream=bool(raw.get("stream", False)),
        max_tokens=max(1, min(2048, int(raw.get("max_tokens", 128)))),
        stop=stop,
        auto_page=auto_page,
        mount_domains=mount_domains,
    )


def format_chat_prompt(messages: Sequence[Mapping[str, str]]) -> str:
    """Format OpenAI messages into a clean, zero-template-crutch multi-turn prompt."""
    if len(messages) == 1 and messages[0].get("role") == "user":
        return messages[0]["content"]
    parts: list[str] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "").strip()
        if not content:
            continue
        if role == "system":
            parts.append(f"System: {content}")
        elif role == "assistant":
            parts.append(f"Assistant: {content}")
        else:
            parts.append(f"User: {content}")
    parts.append("Assistant:")
    return "\n".join(parts)


def new_completion_id() -> str:
    return f"chatcmpl-loom-{uuid.uuid4().hex[:12]}"


def build_models_response(model_id: str, active_domains: Sequence[str], library_count: int) -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": model_id,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "rogueweights-loom",
                "loom": {
                    "active_cartridges": list(active_domains),
                    "library_size": int(library_count),
                },
            }
        ],
    }


def build_completion_response(
    req_id: str,
    model_id: str,
    text: str,
    *,
    prompt_tokens: int,
    completion_tokens: int,
    finish_reason: str = "stop",
    loom_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": req_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "total_tokens": int(prompt_tokens + completion_tokens),
        },
    }
    if loom_meta is not None:
        out["loom"] = dict(loom_meta)
    return out


def format_sse_chunk(
    req_id: str,
    model_id: str,
    delta_text: str | None,
    *,
    role: str | None = None,
    finish_reason: str | None = None,
    loom_meta: Mapping[str, Any] | None = None,
) -> bytes:
    delta: dict[str, Any] = {}
    if role is not None:
        delta["role"] = role
    if delta_text is not None:
        delta["content"] = delta_text
    payload: dict[str, Any] = {
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model_id,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if loom_meta is not None:
        payload["loom"] = dict(loom_meta)
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n".encode("utf-8")


def serialize_page_event(ev: PageEvent) -> dict[str, Any]:
    return {
        "step": ev.token_step,
        "is_prefill": ev.is_prefill,
        "mounted": list(ev.decision.mounted),
        "evicted": list(ev.decision.evicted),
        "active_domains": list(ev.decision.active_domains),
        "mount_ms": ev.mount_ms,
        "base_kept_mass": round(ev.decision.base_kept_mass, 4),
        "total_kept_mass": round(ev.decision.total_kept_mass, 4),
    }


class MockLoomBackend:
    """Pure-CPU zero-GPU backend using real `CartridgePager` for instant `loom serve --mock` testing."""

    _KEYWORDS: dict[str, tuple[str, ...]] = {
        "swahili_vocab": ("swahili", "maji", "samaki", "hospitali"),
        "finnish_vocab": ("finnish", "sairaala", "vesi", "suomi"),
        "rust_systems": ("rust", "arc", "mutex", "borrow", "cargo"),
        "sql_patterns": ("sql", "select", "distinct", "join", "where"),
        "tarot_arcana": ("tarot", "arcana", "fool", "death"),
    }

    def __init__(self, *, model_id: str = "loom-mock-qwen4") -> None:
        self.model_id = model_id
        self.auto_page = True
        base = CartridgeEntry("base_glue", Path("/mock/base_glue"), {4: (0, 1), 5: (0, 1), 6: (0, 1), 7: (0, 1)}, is_base_glue=True)
        entries = [
            CartridgeEntry("swahili_vocab", Path("/mock/swahili_vocab"), {4: (0, 2, 3), 5: (0, 2, 3), 6: (0, 2, 3), 7: (0, 2, 3)}, discovery_mechanism="manifold_scry_3d"),
            CartridgeEntry("finnish_vocab", Path("/mock/finnish_vocab"), {4: (0, 4, 5), 5: (0, 4, 5), 6: (0, 4, 5), 7: (0, 4, 5)}, discovery_mechanism="manifold_scry_3d"),
            CartridgeEntry("rust_systems", Path("/mock/rust_systems"), {4: (0, 6, 7), 5: (0, 6, 7), 6: (0, 6, 7), 7: (0, 6, 7)}, discovery_mechanism="static_scry_3d_dc"),
            CartridgeEntry("sql_patterns", Path("/mock/sql_patterns"), {4: (0, 8, 9), 5: (0, 8, 9), 6: (0, 8, 9), 7: (0, 8, 9)}, discovery_mechanism="static_scry_3d_dc"),
            CartridgeEntry("tarot_arcana", Path("/mock/tarot_arcana"), {4: (0, 10, 11), 5: (0, 10, 11), 6: (0, 10, 11), 7: (0, 10, 11)}, discovery_mechanism="manifold_scry_3d"),
        ]
        self.index = CartridgeLibraryIndex(entries, layer_start=4, num_layers=4, num_experts=16, base_glue=base)
        self.pager = CartridgePager(self.index, max_active=2, ema_decay=0.35, mount_threshold=0.10, evict_threshold=0.04, swap_margin=0.05, min_hold_steps=1)
        self.active_manual: list[str] = []
        self.ctrl = AutoPagingController(self, self.pager, mount_fn=lambda paths: {"n": len(paths)})

    def _active_domains(self) -> list[str]:
        return list(self.pager.active_domains) if self.auto_page else list(self.active_manual)

    def status(self) -> dict[str, Any]:
        return {
            "mode": "mock",
            "model_id": self.model_id,
            "host": "mock-1b",
            "auto_page": self.auto_page,
            "max_active": self.pager.max_active,
            "pinned_base_glue": self.index.base_glue.domain_id if self.index.base_glue else None,
            "active_cartridges": self._active_domains(),
            "library_size": len(self.index.entries),
            "memory_gb": 0.0,
            "recent_events": [serialize_page_event(e) for e in self.ctrl.events[-8:]],
        }

    def list_cartridges(self) -> list[dict[str, Any]]:
        act = set(self._active_domains())
        return [
            {
                "domain_id": e.domain_id,
                "discovery_mechanism": e.discovery_mechanism,
                "active": e.domain_id in act,
                "n_distinctive_experts": int(self.index.distinctive_counts[i]),
            }
            for i, e in enumerate(self.index.entries)
        ]

    def mount_domains(self, domains: Sequence[str]) -> dict[str, Any]:
        unknown = [d for d in domains if d not in self.index.domain_to_idx]
        if unknown:
            raise ValueError(f"Unknown cartridge domain(s): {unknown}")
        self.auto_page = False
        self.active_manual = list(dict.fromkeys(domains))
        return {"active_cartridges": list(self.active_manual), "auto_page": False, "mount_ms": 0.1}

    def set_autopage(self, enabled: bool, max_active: int | None = None) -> dict[str, Any]:
        self.auto_page = bool(enabled)
        if max_active is not None:
            self.pager.max_active = max(1, int(max_active))
        return {"auto_page": self.auto_page, "max_active": self.pager.max_active, "active_cartridges": self._active_domains()}

    def _sim_mass(self, prompt: str) -> np.ndarray:
        low = prompt.lower()
        m = np.zeros((4, 16), dtype=np.float32)
        m[:, 0] = 0.20
        matched = [dom for dom, kws in self._KEYWORDS.items() if any(k in low for k in kws)]
        if not matched:
            m[:, 0], m[:, 1] = 0.5, 0.5
        else:
            share = 0.80 / len(matched)
            for dom in matched:
                ent = self.index.entries[self.index.domain_to_idx[dom]]
                for li, eids in ent.expert_map.items():
                    non_base = [e for e in eids if e not in (0, 1)]
                    for e in non_base:
                        m[li - 4, e] += share / max(len(non_base), 1)
        return m.reshape(-1)

    def stream_chat(self, req: ChatRequest) -> tuple[Iterator[str], dict[str, Any]]:
        prompt = format_chat_prompt(req.messages)
        use_auto = self.auto_page if req.auto_page is None else req.auto_page
        events: list[dict[str, Any]] = []
        if req.mount_domains is not None:
            self.mount_domains(req.mount_domains)
            active = list(self.active_manual)
        elif use_auto:
            ev = self.ctrl.step_from_mass(self._sim_mass(prompt), token_step=0, is_prefill=True, apply_mount=True)
            if ev.decision.changed:
                events.append(serialize_page_event(ev))
            active = list(ev.decision.active_domains)
        else:
            active = list(self.active_manual)

        reply = f"[mock loom | bay={active or ['base_glue']}] Received: {req.messages[-1]['content'][:80]}"
        words = reply.split(" ")
        meta: dict[str, Any] = {
            "active_cartridges": active,
            "page_events": events,
            "prompt_tokens": max(1, len(prompt.split())),
            "completion_tokens": len(words),
            "decode_tok_s": 100.0,
            "ttft_ms": 1.0,
        }

        def _gen() -> Iterator[str]:
            for i, w in enumerate(words[: req.max_tokens]):
                yield ("" if i == 0 else " ") + w

        return _gen(), meta
