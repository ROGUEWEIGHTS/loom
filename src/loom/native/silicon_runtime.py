# Depends on: __future__, pathlib, sqlite3, typing, numpy, loom.native.{silicon_alu,silicon_logic,silicon_oracle_cache,silicon_sandbox,silicon_science,silicon_sqlite,silicon_util} (lazy mlx.core, loom.native.{memory_b,open_set_router,stream,tucker_cartridge}).
# Provides: Unified Organ-4 Silicon Co-Processor runtime deck (`SiliconCoprocessorDeck`, `load_silicon_cones`, `encode_memory_b_texts`, `wrap_atlas_with_cached_router`, `handle_silicon_slash_command`) wiring calibrated loop-0 cones (ALU, Logic/Z3/SymPy, Util, Science, Fact), live Memory B text encoding, Read-Only SQLite analyst, and AST Python sandbox into `loom native`.
"""Unified Organ-4 Silicon Co-Processor deck & Memory B live text helper for `loom native`."""

from __future__ import annotations

from pathlib import Path
import sqlite3
from typing import Any, Mapping, Sequence

import numpy as np

from loom.native.silicon_alu import GeometricConeGate, find_digit_token_ids, try_eval_math_trigger
from loom.native.silicon_logic import try_eval_logic_trigger
from loom.native.silicon_oracle_cache import PersistentFactCache
from loom.native.silicon_sandbox import extract_python_code, run_python_sandbox, run_self_healing_code_loop
from loom.native.silicon_science import try_eval_science_trigger
from loom.native.silicon_sqlite import format_sqlite_result, run_sqlite_analyst_loop
from loom.native.silicon_util import try_eval_util_trigger

CONE_ORDER: tuple[str, ...] = ("science", "util", "logic", "alu", "fact")


def load_silicon_cones(cone_paths: Mapping[str, Path]) -> dict[str, GeometricConeGate]:
    """Load calibrated zero-weight loop-0 `GeometricConeGate` `.npz` files (<10 ms total)."""
    out: dict[str, GeometricConeGate] = {}
    for key, p in sorted(cone_paths.items()):
        fp = Path(p).expanduser()
        if not fp.is_file():
            continue
        z = np.load(fp)
        out[str(key)] = GeometricConeGate(
            direction=z["direction"].astype(np.float64),
            neutral_mean=z["neutral_mean"].astype(np.float64),
            threshold=float(np.asarray(z["threshold"]).reshape(-1)[0]),
            name=f"silicon_{key}",
        )
    return out


def encode_memory_b_texts(model: Any, tok: Any, facts: Sequence[str], *, max_tokens: int = 32) -> Any | None:
    """Encode human-readable <=32-token facts into v1.5 Memory B in milliseconds (`0` SGD)."""
    if getattr(model, "mem_b", None) is None or not facts:
        return None
    import mlx.core as mx
    from loom.native.memory_b import FactBankMLX

    eos_raw = tok.token_to_id("<eos>")
    eos_id = 0 if eos_raw is None else int(eos_raw)
    ks, vs = [], []
    for st in range(0, len(facts), 128):
        batch = [str(f).strip() for f in facts[st : st + 128] if str(f).strip()]
        if not batch:
            continue
        enc_l = []
        for txt in batch:
            enc = tok.encode(txt)
            ids = list(enc.ids) if hasattr(enc, "ids") else list(enc)
            enc_l.append(ids[:max_tokens] if ids else [eos_id])
        ml = max(max(len(e) for e in enc_l), 2)
        arr = np.full((len(enc_l), ml), eos_id, dtype=np.int32)
        msk = np.zeros((len(enc_l), ml), dtype=np.bool_)
        for i, e in enumerate(enc_l):
            arr[i, : len(e)] = e
            msk[i, : len(e)] = True
        x, v0 = model.embed(mx.array(arr, dtype=mx.int32)), None
        for layer in model.prelude:
            x, v0, _ = layer(x, model._cos, model._sin, 0, v0, None)
        k_b, v_b = model.mem_b.encode_kv(x, fact_mask=mx.array(msk))
        mx.eval(k_b, v_b)
        ks.append(k_b)
        vs.append(v_b)
    if not ks:
        return None
    return FactBankMLX(keys=mx.concatenate(ks, axis=0), values=mx.concatenate(vs, axis=0))


def wrap_atlas_with_cached_router(atlas_mod: Any, router_cache_path: Path | None) -> Any:
    """Wrap a `SharedReadAtlasMLX` with its bundle `router_cache*.npz` OpenSetAtlasRouterMLX when available."""
    from loom.native.tucker_cartridge import SharedReadAtlasMLX

    if not isinstance(atlas_mod, SharedReadAtlasMLX):
        return atlas_mod
    if router_cache_path is None or not Path(router_cache_path).is_file():
        if atlas_mod.top_k is None:
            atlas_mod.top_k = 1
        return atlas_mod
    try:
        z = np.load(router_cache_path)
        req = ("bases40", "q_peel16", "inv_chols40", "proj_means40", "p_mus40", "p_sds40", "t_prom16")
        if not all(k in z.files for k in req) or len(atlas_mod.skill_names) != 16:
            if atlas_mod.top_k is None:
                atlas_mod.top_k = 1
            return atlas_mod
        from loom.native.open_set_router import ExpertRouteRecord, OpenSetAtlasRouterMLX

        rt = OpenSetAtlasRouterMLX(
            int(atlas_mod.d_model),
            scoring_mode="covector_whitened_wh",
            threshold_mode="bonferroni",
            alpha=0.05,
            use_dual_prominence_gate=True,
            prominence_threshold=float(np.asarray(z["t_prom16"]).reshape(-1)[0]),
            q_shared_in=atlas_mod.q_shared_in,
        )
        bases, q_peel = z["bases40"], z["q_peel16"]
        inv_c, p_m, p_mu, p_sd = z["inv_chols40"], z["proj_means40"], z["p_mus40"], z["p_sds40"]
        for i, nm in enumerate(atlas_mod.skill_names):
            ex = atlas_mod.experts[i]
            rec = ExpertRouteRecord(
                nm, "specialist", bases[i], inv_c[i], p_m[i], q_peel[i],
                prompt_null_mean=float(p_mu[i]), prompt_null_std=float(p_sd[i]),
            )
            rt.mount_expert(rec, lambda hx, q_sh, _ex=ex: _ex.forward_with_shared(hx, q_sh)[0])
        return rt
    except Exception:
        if atlas_mod.top_k is None:
            atlas_mod.top_k = 1
        return atlas_mod


class SiliconCoprocessorDeck:
    """Manages calibrated loop-0 Silicon Cones, Memory B live facts, SQLite DB, and Python Sandbox."""

    def __init__(
        self,
        cones: Mapping[str, GeometricConeGate] | None = None,
        *,
        tok: Any | None = None,
        enabled: bool = True,
    ) -> None:
        self.cones: dict[str, GeometricConeGate] = dict(cones or {})
        self.enabled: dict[str, bool] = {k: bool(enabled) for k in self.cones}
        self.digit_mask_ids: Any | None = None
        if tok is not None and self.cones and hasattr(tok, "get_vocab_size"):
            try:
                import mlx.core as mx

                ids = find_digit_token_ids(int(tok.get_vocab_size()), lambda i: tok.decode([i]))
                self.digit_mask_ids = mx.array(ids, dtype=mx.int32)
            except Exception:
                self.digit_mask_ids = None
        self.fact_cache = PersistentFactCache()
        self.facts: list[str] = []
        self.db_conn: sqlite3.Connection | None = None
        self.db_path: str | None = None
        self.last_cone_scores: dict[str, float] = {}

    def active_cone_names(self) -> list[str]:
        return sorted(k for k, on in self.enabled.items() if on and k in self.cones)

    def has_active_cones(self) -> bool:
        return any(on and (k in self.cones) for k, on in self.enabled.items())

    def set_cone(self, key: str, on: bool) -> bool:
        k = str(key).strip().lower()
        if k not in self.cones:
            return False
        self.enabled[k] = bool(on)
        return True

    def score_prompt(self, model: Any, tok: Any, text: str) -> tuple[dict[str, bool], dict[str, float]]:
        """Run zero-weight loop-0 cone scoring on `text` -> `(active_map, score_map)`."""
        if not self.has_active_cones():
            self.last_cone_scores = {}
            return {}, {}
        import mlx.core as mx
        from loom.native.open_set_router import extract_loop0_prewrite_tap

        enc = tok.encode(text)
        ids = list(enc.ids) if hasattr(enc, "ids") else list(enc)
        if not ids:
            self.last_cone_scores = {}
            return {}, {}
        _, hc0 = extract_loop0_prewrite_tap(model, mx.array([ids], dtype=mx.int32))
        h_tap = np.asarray(hc0[0].astype(mx.float32), dtype=np.float64)
        active: dict[str, bool] = {}
        scores: dict[str, float] = {}
        for k, gate in self.cones.items():
            if self.enabled.get(k, False):
                on, sc = gate.is_active(h_tap, drop_first=True)
                active[k] = bool(on)
                scores[k] = round(float(sc), 4)
        self.last_cone_scores = scores
        return active, scores

    def probe_trigger(
        self,
        probe_txt: str,
        active_cones: Mapping[str, bool],
        *,
        is_user_query: bool = False,
        stop_strings: tuple[str, ...] = (),
    ) -> tuple[str, str] | None:
        """Check enabled active Silicon Co-Processors in priority order -> `(kind, inject_text)`."""
        term = "" if is_user_query else ("\n\n" if "\n\n" in stop_strings else "\n")
        prefix = "" if is_user_query or probe_txt.endswith((" ", "\n")) else " "
        for key, fn in (
            ("science", try_eval_science_trigger),
            ("util", try_eval_util_trigger),
            ("logic", try_eval_logic_trigger),
        ):
            if active_cones.get(key):
                res = fn(probe_txt)
                if res is not None:
                    return key, f"{prefix}{res.value}{term}"
        if active_cones.get("alu"):
            trig = try_eval_math_trigger(probe_txt)
            if trig is not None:
                val = trig[1].lstrip() if is_user_query else trig[1]
                return "alu", (f"{val}{term}" if is_user_query else val)
        return None

    def update_memory_b(self, model: Any, tok: Any, new_fact: str | None = None, *, clear: bool = False) -> int:
        if clear:
            self.facts.clear()
            model.mount_fact_bank(None)
            return 0
        if new_fact is not None and str(new_fact).strip():
            self.facts.append(str(new_fact).strip())
        bk = encode_memory_b_texts(model, tok, self.facts)
        return model.mount_fact_bank(bk)

    def attach_db(self, path: str | None) -> str | None:
        if self.db_conn is not None:
            self.db_conn.close()
            self.db_conn, self.db_path = None, None
        if path:
            p = Path(path).expanduser().resolve()
            self.db_conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
            self.db_path = str(p)
        return self.db_path

    def ask_db(
        self, model: Any, tok: Any, question: str, *, k_loops: int = 4, max_tokens: int = 72,
    ) -> dict[str, Any]:
        """Run Organ 3 SQL cartridge + Organ 4 Read-Only SQLite Schema Linker & Self-Repair."""
        if self.db_conn is None:
            raise RuntimeError("No SQLite database attached; pass --db <path.sqlite> or use /db <path>.")
        from loom.native.stream import generate_native

        sql_names = [n for n in model.list_cartridges() if "sql" in n.lower()]
        saved_carts = dict(getattr(model, "_cartridges", {}))
        saved_alphas = dict(getattr(model, "_cart_alphas", {}))
        saved_router = getattr(model, "_cart_router", None)
        try:
            if sql_names:
                chosen = sorted(sql_names)[-1]
                model._cartridges = {chosen: saved_carts[chosen]}
                model._cart_alphas = {chosen: saved_alphas.get(chosen, 1.0)}
                model._cart_router = None

            def _gen(prompt: str) -> str:
                res = generate_native(
                    model, tok, prompt, k_loops=k_loops, max_tokens=max_tokens,
                    temp=0.0, rep_penalty=1.02, stop_strings=("\n", "\n\n"),
                )
                return res.text

            tr = run_sqlite_analyst_loop(self.db_conn, question, _gen, max_neural_repairs=1, use_schema_linker=True)
        finally:
            model._cartridges = saved_carts
            model._cart_alphas = saved_alphas
            model._cart_router = saved_router
        return {
            "sql": tr.final_sql,
            "answer": format_sqlite_result(tr.result),
            "ok": tr.result.ok,
            "repaired_by": tr.repaired_by,
            "elapsed_ms": round(tr.result.elapsed_ms, 2),
        }

    def ask_code_reflex(
        self, model: Any, tok: Any, prompt: str, fn_name: str, tests: list[str], *, chat_fmt: Any = None,
    ) -> dict[str, Any]:
        """Run Organ 4 #5 AST-guarded Python Sandbox Self-Healing Reflex Loop."""
        from loom.native.stream import generate_native

        def _gen(p: str, k: int, temp: float) -> str:
            cp = chat_fmt([], p) if (chat_fmt is not None and "Previous buggy attempt:" not in p) else p
            res = generate_native(
                model, tok, cp, k_loops=k, max_tokens=160, temp=temp,
                rep_penalty=1.05, stop_strings=("\nUser:", "User:", "\n\n\n"),
            )
            return res.text

        tr = run_self_healing_code_loop(prompt, fn_name, tests, _gen)
        return {
            "passed": tr.passed, "stage": tr.solved_at_stage, "attempts": tr.attempts,
            "code": tr.best_code, "elapsed_s": round(tr.total_ms / 1000.0, 2),
            "error_type": tr.best_result.error_type,
        }


def handle_silicon_slash_command(
    line: str, model: Any, tok: Any, deck: SiliconCoprocessorDeck, history: Sequence[tuple[str, str]],
) -> bool:
    """Handle Organ-4 / Memory-B interactive slash commands; return True if consumed."""
    parts = line.split()
    cmd = parts[0] if parts else ""
    if cmd == "/coprocs":
        st = {k: ("ON" if deck.enabled.get(k) else "OFF") for k in sorted(deck.cones)}
        print(f"Silicon Cones: {st} | SQLite DB: {deck.db_path or 'none'} | MemB facts: {len(deck.facts)}")
        return True
    if cmd in ("/alu", "/logic", "/util", "/science", "/fact-cone") and len(parts) >= 2:
        ck = "fact" if cmd == "/fact-cone" else cmd[1:]
        on = parts[1].strip().lower() in ("on", "1", "true")
        ok = deck.set_cone(ck, on)
        print(f"Silicon {ck.upper()}: {'ON' if (ok and on) else 'OFF'}" + ("" if ok else " (cone not loaded)"))
        return True
    if line == "/facts clear":
        deck.update_memory_b(model, tok, clear=True)
        print("Unmounted Memory B fact bank (0 facts).")
        return True
    if line.startswith("/fact "):
        n_f = deck.update_memory_b(model, tok, line.split(None, 1)[1])
        print(f"Encoded & mounted Memory B fact bank ({n_f} facts, 0 SGD).")
        return True
    if line.startswith("/cache "):
        p = Path(line.split(None, 1)[1].strip()).expanduser().resolve()
        if p.exists():
            n_ld = deck.fact_cache.load(p)
            deck.facts = deck.fact_cache.all_facts()
            n_m = deck.update_memory_b(model, tok)
            print(f"Loaded {n_ld} Oracle Cache facts -> mounted {n_m} in Memory B.")
        else:
            deck.fact_cache.save(p)
            print(f"Saved {len(deck.fact_cache)} Oracle Cache facts -> {p}")
        return True
    if line.startswith("/db "):
        arg = line.split(None, 1)[1].strip()
        p_db = deck.attach_db(None if arg in ("off", "close", "none") else arg)
        print(f"SQLite DB: {p_db or 'detached'}")
        return True
    if cmd == "/exec":
        src = line.split(None, 1)[1] if " " in line else (extract_python_code(history[-1][1]) if history else "")
        sr = run_python_sandbox(src)
        status = "PASS" if sr.passed else str(sr.error_type)
        print(f"[sandbox: {status} ({sr.elapsed_ms:.1f}ms)] {sr.stdout or sr.error_msg or ''}")
        return True
    return False
