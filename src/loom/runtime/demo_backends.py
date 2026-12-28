# Depends on: __future__, gc, json, pathlib, time, typing, loom.runtime.{catalog,demo_scenarios,demo_ui} (lazy mlx.core, mlx_lm, loom.pack, loom.runtime.{console,engine,equivariant_bsd_gate}).
# Provides: Shared demo asset discovery & host streaming helpers (`scan_cart_dirs`, `find_core_dir`, `stream_host_mlx`, `log_softmax_mx`, `decode_delta`), `MockCoprocDemoEngine` (zero-GPU preview), and `Qwen4CoprocDemoEngine` (live 4B + 35B LoomCore X-Ray streamer).
"""Shared helpers, zero-GPU mock engine, and live 4B+35B Co-Processor demo engine."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import time
from typing import Any, Iterator, Sequence

from loom.runtime.catalog import HOST_SPECS, default_loom_dir
from loom.runtime.demo_scenarios import DemoAct, DemoPreset, build_mock_traces
from loom.runtime.demo_ui import TokenTrace, host_total_ram_gb


def scan_cart_dirs(roots: Sequence[Path]) -> tuple[Path | None, dict[str, Path]]:
    """Discover base-glue and specialist `.loomcart` packages across candidate roots."""
    base_glue: Path | None = None
    carts: dict[str, Path] = {}
    subdirs = ("", "cartridges_v2_bf16", "cartridges_scry_q4", "cartridges_q4")
    for root in roots:
        if not root or not root.is_dir():
            continue
        for sub in subdirs:
            d = root / sub if sub else root
            if not d.is_dir():
                continue
            for p in sorted(d.glob("*.loomcart")):
                mp = p / "manifest.json"
                if not mp.is_file():
                    continue
                try:
                    m = json.loads(mp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                dom = str(m.get("domain_id") or p.name.split("__")[0])
                role = str(m.get("cartridge_role") or "")
                if role == "base_glue" or "base_glue" in p.name or "base_glue" in dom:
                    if base_glue is None:
                        base_glue = p
                else:
                    clean = dom.removesuffix("_397b_wf2").removesuffix("_wf2")
                    carts.setdefault(clean, p)
                    carts.setdefault(dom, p)
    return base_glue, carts


def find_core_dir(root: Path, names: Sequence[str], override: Path | None) -> Path:
    if override is not None:
        p = Path(override).expanduser()
        if (p / "manifest.json").is_file() or (p / "loomcore.safetensors").is_file():
            return p
        raise FileNotFoundError(f"LoomCore not found at --core {p}")
    for name in names:
        cand = root / name
        if (cand / "manifest.json").is_file() or (cand / "loomcore.safetensors").is_file():
            return cand
    raise FileNotFoundError(f"Could not locate {names[0]} under {root}. Pass --core or --models-dir (or set LOOM_HOME).")


def format_demo_prompt(tok: Any, prompt: str, *, use_chat_template: bool) -> str:
    if not use_chat_template:
        return prompt
    tpl = getattr(tok, "apply_chat_template", None)
    if callable(tpl) and getattr(tok, "chat_template", None):
        msgs = [{"role": "user", "content": prompt}]
        try:
            return str(tpl(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
        except TypeError:
            return str(tpl(msgs, tokenize=False, add_generation_prompt=True))
    return f"User: {prompt}\nAssistant:"


def collect_eos_ids(tok: Any) -> set[int]:
    out: set[int] = set()
    raw = getattr(tok, "eos_token_id", None)
    if isinstance(raw, int):
        out.add(raw)
    elif isinstance(raw, (list, tuple, set)):
        out.update(int(x) for x in raw if x is not None)
    conv = getattr(tok, "convert_tokens_to_ids", None)
    if callable(conv):
        for s in ("<|im_end|>", "<|endoftext|>"):
            try:
                tid = conv(s)
                if isinstance(tid, int) and tid >= 0:
                    out.add(tid)
            except Exception:
                pass
    return out


def log_softmax_mx(x: Any) -> Any:
    import mlx.core as mx

    xf = x.astype(mx.float32)
    return xf - mx.logsumexp(xf, axis=-1, keepdims=True)


def decode_delta(tok: Any, all_ids: list[int], prev: str) -> tuple[str, str]:
    clean = tok.decode(all_ids).rstrip("\ufffd")
    piece = clean[len(prev):] if len(clean) >= len(prev) else ""
    return piece, (clean if piece else prev)


def stream_host_mlx(host_m: Any, tok: Any, eos: set[int], act: DemoAct, *, stats_out: dict[str, Any]) -> Iterator[TokenTrace]:
    """Stream greedy tokens from an intact local MLX host model with live TTFT/tok-s telemetry."""
    import mlx.core as mx

    t0 = time.perf_counter()
    prompt = format_demo_prompt(tok, act.prompt, use_chat_template=act.use_chat_template)
    ids = list(tok.encode(prompt, add_special_tokens=False))
    h_cache = host_m.make_cache()
    tok_id = int(mx.argmax(host_m(mx.array([ids], dtype=mx.int32), cache=h_cache)[0, -1, :]).item())
    t_first = time.perf_counter()
    all_ids, prev, acc, n_gen = list(ids), tok.decode(ids), "", 0
    for step in range(act.max_tokens):
        if tok_id in eos:
            break
        all_ids.append(tok_id)
        piece, prev = decode_delta(tok, all_ids, prev)
        n_gen += 1
        if piece:
            acc += piece
            dt = max(1e-6, time.perf_counter() - t_first)
            stats_out.update({
                "ttft_ms": round((t_first - t0) * 1000.0, 1),
                "decode_tok_s": round(max(1, n_gen - 1) / dt, 1) if n_gen > 1 else 0.0,
                "text": acc.strip(),
            })
            yield TokenTrace(piece=piece)
            if "\n" in acc and n_gen >= 3:
                break
        if step + 1 >= act.max_tokens:
            break
        tok_id = int(mx.argmax(host_m(mx.array([[tok_id]], dtype=mx.int32), cache=h_cache)[0, -1, :]).item())
    stats_out.setdefault("text", acc.strip())


class _HostTapHook:
    def __init__(self, orig: Any, li: int, sink: dict[int, Any]):
        self._orig, self._li, self._sink = orig, li, sink

    def __call__(self, x: Any, *args: Any, **kwargs: Any) -> Any:
        self._sink[self._li] = x[0]
        return self._orig(x, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig, name)


class MockCoprocDemoEngine:
    """Zero-GPU animated preview engine for Linux/CPU/CI verification (honestly tagged SIMULATED)."""

    def __init__(self, preset: DemoPreset) -> None:
        self.preset = preset
        self.simulated = True
        self.host_label = "Qwen3.5-4B (Q4)"
        self.core_label = "LoomCore-397B" if preset.arch == "qwen35" else "LoomCore-35B-Lite"
        self.total_ram_gb = host_total_ram_gb()
        self.available_domains = {d for a in preset.acts for d in (*a.domain_candidates, *a.ctrl_candidates)}
        self._active_gb = 11.4 if preset.arch == "qwen35" else 6.8
        self._peak_gb = self._active_gb + 0.4

    def ram_gb(self) -> tuple[float, float]:
        return self._active_gb, self._peak_gb

    def mount_domain(self, domain: str | None, *, is_ctrl: bool = False) -> dict[str, Any]:
        k = (2048 if self.preset.arch == "qwen35" else 2354) if domain else 0
        self._active_gb = (13.8 if self.preset.arch == "qwen35" else 8.4) if domain else (8.1 if self.preset.arch == "qwen35" else 5.2)
        self._peak_gb = max(self._peak_gb, self._active_gb)
        return {"domain": domain, "union_k": k, "mount_ms": 148.0 if domain else 0.0, "is_ctrl": is_ctrl}

    def stream_host(self, act: DemoAct, *, stats_out: dict[str, Any]) -> Iterator[TokenTrace]:
        stats_out.update({"ttft_ms": 34.0, "decode_tok_s": 54.2, "text": act.mock_host})
        yield from build_mock_traces(act.mock_host, peak_kl=0.0)

    def stream_coproc(self, act: DemoAct, *, is_ctrl: bool, stats_out: dict[str, Any]) -> Iterator[TokenTrace]:
        txt = act.mock_ctrl if is_ctrl else act.mock_loom
        spikes = () if is_ctrl else act.mock_spike_words
        pk = 0.25 if is_ctrl else act.mock_peak_kl
        spd = 26.4 if self.preset.arch == "qwen35" else 41.8
        stats_out.update({"ttft_ms": 72.0, "decode_tok_s": spd, "text": txt})
        yield from build_mock_traces(txt, spike_words=spikes, peak_kl=pk)


class Qwen4CoprocDemoEngine:
    """Live pure-MLX 4B + 2.84 GB Qwen4-35B LoomCore X-Ray Co-Processor engine."""

    def __init__(
        self, *, models_dir: Path | None, core_dir: Path | None, key_dir: Path | None,
        base_glue: Path | None, carts_dir: Path | None, host_key: str = "qwen35_4b",
        bf16_host: bool = False, verify_sha: bool = False, alpha_max: float = 0.95,
    ) -> None:
        import mlx.core as mx
        from mlx_lm import load as mlx_load
        from loom.pack.quantize import quantize_host_in_memory
        from loom.pack.schema import load_loomkey
        from loom.runtime.console import resolve_local_hf_snapshot
        from loom.runtime.engine import LoomCoreRuntime

        self._mx, self.simulated, self.alpha_max = mx, False, float(alpha_max)
        self.total_ram_gb = host_total_ram_gb()
        root = Path(models_dir).expanduser() if models_dir else default_loom_dir()
        c_dir = find_core_dir(root, ("LoomCore-v1.1-qwen4-lite", "LoomCore-v1.1-qwen4-q4", "LoomCore-v1.0-qwen4"), core_dir)
        hspec = HOST_SPECS[host_key]
        k_dir = Path(key_dir).expanduser() if key_dir else None
        if k_dir is None:
            for cand in (root / "keys_fp16" / hspec.key_filename, root / "keys" / hspec.key_filename, root / hspec.key_filename):
                if (cand / "manifest.json").is_file():
                    k_dir = cand
                    break
        if k_dir is None:
            raise FileNotFoundError(f"Missing Plato's Key {hspec.key_filename} under {root}. Run `loom pull --host {host_key}` or pass --key.")

        glue_found, carts = scan_cart_dirs([p for p in (carts_dir, root) if p is not None])
        self.base_glue = Path(base_glue).expanduser() if base_glue else glue_found
        self.carts, self.available_domains = carts, set(carts.keys())
        short_host = hspec.display_name.split(" ", 1)[-1] if hspec.display_name.startswith(("Alibaba ", "AllenAI ", "Google ", "NVIDIA ", "HuggingFace ")) else hspec.display_name
        self.host_label = f"{short_host} ({'BF16' if bf16_host else 'Q4'})"
        self.core_label = c_dir.name

        self.host_m, self.tok = mlx_load(resolve_local_hf_snapshot(hspec.repo) or hspec.repo)
        if hspec.default_q4 and not bf16_host:
            quantize_host_in_memory(self.host_m, bits=4, group_size=64)
        mx.eval(self.host_m.parameters())
        inner = getattr(self.host_m, "model", self.host_m)
        self.layers = inner.language_model.layers if hasattr(inner, "language_model") else inner.layers
        self.eos = collect_eos_ids(self.tok)

        self.rt = LoomCoreRuntime(c_dir, load_l00_forge=True, verify_sha=verify_sha)
        km, karr = load_loomkey(k_dir, preserve_compact=True)
        self.cut_layer = int(km["donor"]["cut_layer"])
        self.taps = tuple(int(t) for t in km["host"]["tap_layers"])
        d_m = int(self.rt.model.args.hidden_size)
        scale = float(karr["W_scale"].reshape(-1)[0]) if "W_scale" in karr else 1.0
        self.W_mx = (mx.array(karr["W_key"], dtype=mx.float32) * scale)[:, : 3 * d_m].astype(mx.bfloat16)
        mx.eval(self.W_mx)
        self.base_map: dict[int, list[int]] | None = None
        if self.base_glue is not None:
            bm = json.loads((self.base_glue / "manifest.json").read_text(encoding="utf-8"))
            self.base_map = {int(k): [int(x) for x in v] for k, v in bm.get("expert_map", {}).items()}
            self.rt.mount(self.base_glue)
        gc.collect(); mx.clear_cache(); mx.reset_peak_memory()

    def ram_gb(self) -> tuple[float, float]:
        return round(self._mx.get_active_memory() / (1024 ** 3), 2), round(self._mx.get_peak_memory() / (1024 ** 3), 2)

    def _host_step(self, ids: Sequence[int], cache: list[Any]) -> tuple[Any, Any]:
        mx = self._mx
        sink: dict[int, Any] = {}
        saved = {li: self.layers[li] for li in self.taps}
        for li in self.taps:
            self.layers[li] = _HostTapHook(saved[li], li, sink)
        try:
            lg = self.host_m(mx.array([list(ids)], dtype=mx.int32), cache=cache)
        finally:
            for li, orig in saved.items():
                self.layers[li] = orig
        return lg[0, -1, :], mx.concatenate([sink[li] for li in self.taps], axis=-1)

    def mount_domain(self, domain: str | None, *, is_ctrl: bool = False) -> dict[str, Any]:
        paths: list[Path] = [self.base_glue] if self.base_glue is not None else []
        if domain and domain in self.carts:
            paths.append(self.carts[domain])
        info = self.rt.mount(*paths) if paths else self.rt.mount()
        if self.base_map is not None:
            self.rt.set_base_subset_map(self.base_map)
        return {"domain": domain, "union_k": int(info.get("union_k", 0)), "mount_ms": float(info.get("mount_ms", 0.0)), "is_ctrl": is_ctrl}

    def stream_host(self, act: DemoAct, *, stats_out: dict[str, Any]) -> Iterator[TokenTrace]:
        yield from stream_host_mlx(self.host_m, self.tok, self.eos, act, stats_out=stats_out)

    def stream_coproc(self, act: DemoAct, *, is_ctrl: bool, stats_out: dict[str, Any]) -> Iterator[TokenTrace]:
        from loom.runtime.equivariant_bsd_gate import quotient_gate_with_sha_mx

        mx = self._mx
        t0 = time.perf_counter()
        prompt = format_demo_prompt(self.tok, act.prompt, use_chat_template=act.use_chat_template)
        ids = list(self.tok.encode(prompt, add_special_tokens=False))
        h_cache, b_cache, c_cache = self.host_m.make_cache(), self.rt.make_cache(), self.rt.make_cache()
        off = 0

        def _step_pair(step_ids: list[int]) -> tuple[int, TokenTrace]:
            nonlocal off
            lg_h, xh = self._host_step(step_ids, h_cache)
            s3 = self.rt.capture_l00_s3_mx(step_ids, cache=c_cache)
            s012 = (xh.astype(self.W_mx.dtype) @ self.W_mx).astype(mx.bfloat16)[None, :, :]
            h_in = mx.concatenate([s012, s3.astype(mx.bfloat16)], axis=-1)
            self.rt.set_base_only(True)
            lg_b = self.rt.forward_from_cut(self.cut_layer, h_in, cache=b_cache, offset=off)[0, -1, :]
            self.rt.set_base_only(False)
            lg_c = self.rt.forward_from_cut(self.cut_layer, h_in, cache=c_cache, offset=off)[0, -1, :]
            off += len(step_ids)
            lp_h, lp_c, lp_b = log_softmax_mx(lg_h), log_softmax_mx(lg_c), log_softmax_mx(lg_b)
            host_top = int(mx.argmax(lp_h).item())
            comb, sha = quotient_gate_with_sha_mx(lp_h, lp_c, lp_b, alpha_max=self.alpha_max)
            final_top = int(mx.argmax(comb).item())
            return final_top, TokenTrace(
                piece="", kl_surge=float(sha["kl_surge"]), alpha_eff=float(sha["alpha_eff"]),
                sha_score=float(sha["sha_score"]), sha_action=str(sha["sha_action"]),
                host_p_max=float(sha["host_p_max"]), overridden=(final_top != host_top),
            )

        tok, tr = _step_pair(ids)
        t_first = time.perf_counter()
        all_ids, prev, acc, n_gen = list(ids), self.tok.decode(ids), "", 0
        try:
            for step in range(act.max_tokens):
                if tok in self.eos:
                    break
                all_ids.append(tok)
                piece, prev = decode_delta(self.tok, all_ids, prev)
                n_gen += 1
                if piece:
                    acc += piece
                    tr.piece = piece
                    dt = max(1e-6, time.perf_counter() - t_first)
                    stats_out.update({"ttft_ms": round((t_first - t0) * 1000.0, 1), "decode_tok_s": round(max(1, n_gen - 1) / dt, 1) if n_gen > 1 else 0.0, "text": acc.strip()})
                    yield tr
                    if "\n" in acc and n_gen >= 3:
                        break
                if step + 1 >= act.max_tokens:
                    break
                tok, tr = _step_pair([tok])
        finally:
            self.rt.set_base_only(False)
            stats_out.setdefault("text", acc.strip())
