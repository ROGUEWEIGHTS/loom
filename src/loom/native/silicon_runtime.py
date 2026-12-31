# Depends on: __future__, pathlib, sqlite3, typing, numpy, loom.native.{atlas_mount,packs,silicon_alu,silicon_logic,silicon_oracle_cache,silicon_sandbox,silicon_science,silicon_sqlite,silicon_util} (lazy mlx.core, loom.native.{memory_b,mlx_hooks,stream}).
# Provides: Unified Organ-4 Silicon Co-Processor runtime deck (`SiliconCoprocessorDeck`, `load_silicon_cones`, `encode_memory_b_texts`, `handle_silicon_slash_command`, plus re-exported `wrap_atlas_with_cached_router`, `mount_bundle_cartridge`) with strict validation, authoritative Memory B fact store, OS-contained sandbox, and safe SQLite attachment.
"""Unified Organ-4 Silicon Co-Processor deck & Memory B live text helper for `loom native`."""

from __future__ import annotations

from pathlib import Path
import sqlite3
from typing import Any, Mapping, Sequence

import numpy as np

from loom.native.atlas_mount import mount_bundle_cartridge, wrap_atlas_with_cached_router
from loom.native.packs import ensure_sql_cartridge_mounted
from loom.native.silicon_alu import GeometricConeGate, find_digit_token_ids, try_eval_math_trigger
from loom.native.silicon_logic import try_eval_logic_trigger
from loom.native.silicon_oracle_cache import EpistemicPolicy, PersistentFactCache, assess_epistemic_state
from loom.native.silicon_sandbox import extract_python_code, run_python_sandbox, run_self_healing_code_loop
from loom.native.silicon_science import try_eval_science_trigger
from loom.native.silicon_sqlite import format_sqlite_result, run_sqlite_analyst_loop
from loom.native.silicon_util import try_eval_util_trigger


def load_silicon_cones(cone_paths: Mapping[str, Path], *, expected_d_model: int | None = None) -> dict[str, GeometricConeGate]:
    """Load & strictly validate calibrated zero-weight loop-0 `GeometricConeGate` `.npz` files."""
    out: dict[str, GeometricConeGate] = {}
    for key, p in sorted(cone_paths.items()):
        fp = Path(p).expanduser()
        if not fp.is_file():
            raise FileNotFoundError(f"Silicon cone file not found for {key!r}: {fp}")
        with np.load(fp, allow_pickle=False) as z:
            for req in ("direction", "neutral_mean", "threshold"):
                if req not in z.files:
                    raise ValueError(f"Silicon cone {fp.name} missing required key {req!r}")
            direction = np.asarray(z["direction"], dtype=np.float64)
            neutral_mean = np.asarray(z["neutral_mean"], dtype=np.float64)
            thr_arr = np.asarray(z["threshold"], dtype=np.float64).reshape(-1)
        if direction.ndim != 1 or neutral_mean.shape != direction.shape:
            raise ValueError(f"Silicon cone {fp.name} has invalid shapes direction={direction.shape}, neutral_mean={neutral_mean.shape}")
        if expected_d_model is not None and int(direction.shape[0]) != int(expected_d_model):
            raise ValueError(f"Silicon cone {fp.name} width {int(direction.shape[0])} != model d_model={expected_d_model}")
        if thr_arr.size != 1 or not np.isfinite(thr_arr[0]):
            raise ValueError(f"Silicon cone {fp.name} threshold must be a single finite scalar, got {thr_arr.shape}")
        if not (np.all(np.isfinite(direction)) and np.all(np.isfinite(neutral_mean))):
            raise ValueError(f"Silicon cone {fp.name} contains non-finite weights")
        max_abs = float(np.max(np.abs(direction))) if direction.size else 0.0
        if not np.isfinite(max_abs) or max_abs < 1e-30:
            raise ValueError(f"Silicon cone {fp.name} direction has near-zero or non-finite magnitude")
        d_scaled = direction / max_abs
        d_norm = float(np.linalg.norm(d_scaled))
        if not np.isfinite(d_norm) or d_norm < 1e-8:
            raise ValueError(f"Silicon cone {fp.name} direction has invalid norm ({d_norm})")
        out[str(key)] = GeometricConeGate(
            direction=d_scaled / d_norm, neutral_mean=neutral_mean,
            threshold=float(thr_arr[0]), name=f"silicon_{key}",
        )
    return out


def encode_memory_b_texts(model: Any, tok: Any, facts: Sequence[str], *, max_tokens: int = 32) -> Any | None:
    """Encode human-readable <=32-token facts into v1.5 Memory B (`0` SGD); fail loudly on unsupported hosts."""
    if not facts:
        return None
    if getattr(model, "mem_b", None) is None:
        raise ValueError("Host model does not support Memory B (mem_b is None)")
    import mlx.core as mx
    from loom.native.memory_b import FactBankMLX

    eos_raw = tok.token_to_id("<eos>")
    eos_id = 0 if eos_raw is None else int(eos_raw)
    cleaned = [str(f).strip() for f in facts if str(f).strip()]
    if not cleaned:
        return None
    enc_all: list[list[int]] = []
    for txt in cleaned:
        enc = tok.encode(txt)
        ids = list(enc.ids) if hasattr(enc, "ids") else list(enc)
        if not ids:
            raise ValueError(f"Fact encoded to 0 tokens: {txt!r}")
        if len(ids) > int(max_tokens):
            raise ValueError(f"Fact exceeds {max_tokens}-token Memory B limit ({len(ids)} tokens): {txt[:64]!r}")
        enc_all.append(ids)
    ks, vs = [], []
    for st in range(0, len(enc_all), 128):
        batch = enc_all[st : st + 128]
        ml = max(max(len(e) for e in batch), 2)
        arr = np.full((len(batch), ml), eos_id, dtype=np.int32)
        msk = np.zeros((len(batch), ml), dtype=np.bool_)
        for i, e in enumerate(batch):
            arr[i, : len(e)] = e
            msk[i, : len(e)] = True
        x, v0 = model.embed(mx.array(arr, dtype=mx.int32)), None
        for layer in model.prelude:
            x, v0, _ = layer(x, model._cos, model._sin, 0, v0, None)
        k_b, v_b = model.mem_b.encode_kv(x, fact_mask=mx.array(msk))
        mx.eval(k_b, v_b)
        ks.append(k_b); vs.append(v_b)
    return FactBankMLX(keys=mx.concatenate(ks, axis=0), values=mx.concatenate(vs, axis=0))


class SiliconCoprocessorDeck:
    """Manages calibrated loop-0 Silicon Cones, authoritative Memory B fact cache, SQLite DB, and Sandbox."""

    def __init__(self, cones: Mapping[str, GeometricConeGate] | None = None, *, tok: Any | None = None, enabled: bool = True) -> None:
        self.cones: dict[str, GeometricConeGate] = dict(cones or {})
        self.enabled: dict[str, bool] = {k: bool(enabled) for k in self.cones}
        self.digit_mask_ids: Any | None = None
        if tok is not None and self.cones and hasattr(tok, "get_vocab_size"):
            import mlx.core as mx

            ids = find_digit_token_ids(int(tok.get_vocab_size()), lambda i: tok.decode([i]))
            self.digit_mask_ids = mx.array(ids, dtype=mx.int32)
        self.fact_cache = PersistentFactCache()
        self._fact_seq = 0
        self.db_conn: sqlite3.Connection | None = None
        self.db_path: str | None = None
        self.last_cone_scores: dict[str, float] = {}
        self.last_assistant_text: str = ""

    @property
    def facts(self) -> list[str]:
        return self.fact_cache.all_facts()

    def close(self) -> None:
        if self.db_conn is not None:
            self.db_conn.close()
            self.db_conn, self.db_path = None, None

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
        """Run zero-weight loop-0 cone scoring on `text` without importing optional `scry`."""
        if not self.has_active_cones():
            self.last_cone_scores = {}
            return {}, {}
        import mlx.core as mx
        from loom.native.mlx_hooks import extract_loop0_prewrite_tap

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
                active[k] = bool(on); scores[k] = round(float(sc), 4)
        self.last_cone_scores = scores
        return active, scores

    def assess_fact_epistemic(self, model: Any, cone_score: float, generated_text: str, *, entropy_nats: float = 0.0) -> str | None:
        """Evaluate Memory B epistemic telemetry when the Fact Cone fires."""
        mem_b = getattr(model, "mem_b", None)
        if mem_b is None:
            return None
        mounted = getattr(model, "_fact_bank", None) is not None
        m_raw, pn_raw = getattr(mem_b, "last_m_t", None), getattr(mem_b, "last_p_null", None)
        m_t = float(np.mean(np.asarray(m_raw, dtype=np.float32))) if (mounted and m_raw is not None) else 0.0
        p_null = float(np.mean(np.asarray(pn_raw, dtype=np.float32))) if (mounted and pn_raw is not None) else 1.0
        sig = assess_epistemic_state(
            fact_cone_active=True, fact_cone_score=float(cone_score), mem_b_mounted=mounted,
            mem_b_m_t=m_t, mem_b_p_null=p_null, entropy_nats=float(entropy_nats),
            generated_text=str(generated_text), policy=EpistemicPolicy(),
        )
        tag = "FACT_MISS" if sig.needs_escalation else "FACT_HIT"
        return f"{tag}(cone={cone_score:.2f},m_t={m_t:.2f})"

    def _eval_single_clause(self, clause: str, active_cones: Mapping[str, bool]) -> tuple[str, str] | None:
        for key, fn in (("science", try_eval_science_trigger), ("util", try_eval_util_trigger), ("logic", try_eval_logic_trigger)):
            if active_cones.get(key):
                res = fn(clause)
                if res is not None:
                    return key, res.value
        if active_cones.get("alu"):
            trig = try_eval_math_trigger(clause)
            if trig is not None:
                return "alu", trig[1].lstrip()
        return None

    def probe_trigger(self, probe_txt: str, active_cones: Mapping[str, bool], *, is_user_query: bool = False, stop_strings: tuple[str, ...] = ()) -> tuple[str, str] | None:
        """Check enabled active Silicon Co-Processors (aggregating multi-clause compound user queries)."""
        import re

        term = "" if is_user_query else ("\n\n" if "\n\n" in stop_strings else "\n")
        prefix = "" if is_user_query or probe_txt.endswith((" ", "\n")) else " "
        if is_user_query:
            clauses = [c.strip() for c in re.split(r"(?:[.?]\s+(?:Also|And)\s+|\.\s+|\s+and\s+(?:count|compute|find|solve|what|how)\s+)", probe_txt, flags=re.IGNORECASE) if c.strip()]
            if len(clauses) > 1:
                hits: list[tuple[str, str]] = []
                for idx, cl in enumerate(clauses):
                    sub = cl if idx == 0 else re.sub(r"^(?:Also|And)\s+", "", cl, flags=re.IGNORECASE)
                    if sub and not sub.endswith(("=", "?", ":")):
                        # Re-attach natural question/equals hint for split clauses like "Logic: (P->Q), P |- Q" or "compute 0xFF + 0x10"
                        cands = (sub, sub + " =", sub + "?", "How " + sub)
                    else:
                        cands = (sub, "How " + sub)
                    for cand in cands:
                        h = self._eval_single_clause(cand, active_cones)
                        if h is not None and all(v != h[1] for _, v in hits):
                            hits.append(h)
                            break
                if len(hits) >= 2:
                    joined = " | ".join(f"[{k.upper()}] {v}" for k, v in hits)
                    return "multi", f"{prefix}{joined}{term}"
        hit = self._eval_single_clause(probe_txt, active_cones)
        if hit is None:
            return None
        ckind, val = hit
        if ckind == "alu" and not is_user_query:
            return "alu", f"{prefix}{val}{term}" if probe_txt.rstrip().endswith("=") and term else f"{prefix}{val}"
        return ckind, f"{prefix}{val}{term}"

    def _next_fact_key(self, existing: Mapping[str, Any]) -> str:
        while True:
            self._fact_seq += 1
            cand = f"fact_{self._fact_seq:04d}"
            if cand not in existing:
                return cand

    def update_memory_b(self, model: Any, tok: Any, new_fact: str | None = None, *, clear: bool = False, key: str | None = None) -> int:
        if clear:
            model.mount_fact_bank(None)
            self.fact_cache.clear()
            return 0
        prospective = PersistentFactCache()
        prospective._records = {k: dict(v) for k, v in self.fact_cache._records.items()}
        prospective._order = list(self.fact_cache._order)
        clean_new = None if new_fact is None else str(new_fact).strip()
        if clean_new:
            k_use = key.strip() if (key and key.strip()) else self._next_fact_key(prospective._records)
            prospective.upsert(k_use, clean_new, source="user")
        bk = encode_memory_b_texts(model, tok, prospective.all_facts())
        n_m = model.mount_fact_bank(bk)
        self.fact_cache = prospective
        return n_m

    def load_fact_cache(self, model: Any, tok: Any, path: Path) -> int:
        tmp = PersistentFactCache()
        tmp.load(path)
        bk = encode_memory_b_texts(model, tok, tmp.all_facts())
        n_m = model.mount_fact_bank(bk)
        self.fact_cache = tmp
        return n_m

    def attach_db(self, path: str | None) -> str | None:
        if not path:
            self.close()
            return None
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"SQLite database not found: {p}")
        new_conn = sqlite3.connect(f"{p.as_uri()}?mode=ro", uri=True)
        try:
            new_conn.execute("PRAGMA query_only = ON")
            new_conn.execute("SELECT 1").fetchone()
        except Exception:
            new_conn.close()
            raise
        self.close()
        self.db_conn, self.db_path = new_conn, str(p)
        return self.db_path

    def ask_db(self, model: Any, tok: Any, question: str, *, k_loops: int = 4, max_tokens: int = 72, sql_cart: str | None = None) -> dict[str, Any]:
        """Run Organ 3 SQL cartridge + Organ 4 Read-Only SQLite Schema Linker & Self-Repair."""
        if self.db_conn is None:
            raise RuntimeError("No SQLite database attached; pass --db <path.sqlite> or use /db <path>.")
        from loom.native.stream import generate_native

        mounted = model.list_cartridges()
        if sql_cart is not None:
            if sql_cart not in mounted:
                raise ValueError(f"Requested --sql-cart {sql_cart!r} is not mounted (mounted: {mounted})")
            chosen: str | None = sql_cart
        else:
            sql_names = sorted(n for n in mounted if "sql" in n.lower())
            chosen = sql_names[-1] if sql_names else None
        saved_carts = dict(getattr(model, "_cartridges", {}))
        saved_alphas = dict(getattr(model, "_cart_alphas", {}))
        saved_router = getattr(model, "_cart_router", None)
        saved_routed = getattr(model, "_routed_names", None)
        try:
            if chosen is not None:
                model._cartridges = {chosen: saved_carts[chosen]}
                model._cart_alphas = {chosen: saved_alphas.get(chosen, 1.0)}
                model._cart_router = None
                model._routed_names = None

            def _gen(prompt: str) -> str:
                return generate_native(
                    model, tok, prompt, k_loops=k_loops, max_tokens=max_tokens,
                    temp=0.0, rep_penalty=1.02, stop_strings=("\n", "\n\n"),
                ).text

            tr = run_sqlite_analyst_loop(self.db_conn, question, _gen, max_neural_repairs=1, use_schema_linker=True)
        finally:
            model._cartridges, model._cart_alphas = saved_carts, saved_alphas
            model._cart_router, model._routed_names = saved_router, saved_routed
        return {
            "sql": tr.final_sql, "answer": format_sqlite_result(tr.result), "ok": tr.result.ok,
            "repaired_by": tr.repaired_by, "elapsed_ms": round(tr.result.elapsed_ms, 2),
            "sql_cart": chosen,
        }

    def ask_code_reflex(
        self, model: Any, tok: Any, prompt: str, fn_name: str, tests: list[str], *, chat_fmt: Any = None, require_os_isolation: bool = True,
    ) -> dict[str, Any]:
        """Run Organ 4 #5 OS-contained AST-guarded Python Sandbox Self-Healing Reflex Loop."""
        from loom.native.stream import generate_native

        def _gen(p: str, k: int, temp: float) -> str:
            cp = chat_fmt([], p) if (chat_fmt is not None and "Previous buggy attempt:" not in p) else p
            return generate_native(
                model, tok, cp, k_loops=k, max_tokens=160, temp=temp,
                rep_penalty=1.05, stop_strings=("\nUser:", "User:", "\n\n\n"),
            ).text

        tr = run_self_healing_code_loop(prompt, fn_name, tests, _gen, require_os_isolation=require_os_isolation)
        return {
            "passed": tr.passed, "stage": tr.solved_at_stage, "attempts": tr.attempts,
            "code": tr.best_code, "elapsed_s": round(tr.total_ms / 1000.0, 2), "error_type": tr.best_result.error_type,
        }


def handle_silicon_slash_command(
    line: str, model: Any, tok: Any, deck: SiliconCoprocessorDeck, history: Sequence[tuple[str, str]],
) -> bool:
    """Handle Organ-4 / Memory-B interactive slash commands with safe error recovery."""
    parts = line.split()
    cmd = parts[0] if parts else ""
    try:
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
            print("Unmounted Memory B fact bank and cleared fact cache (0 facts).")
            return True
        if line.startswith("/fact "):
            n_f = deck.update_memory_b(model, tok, line.split(None, 1)[1])
            print(f"Encoded & mounted Memory B fact bank ({n_f} facts, 0 SGD).")
            return True
        if line.startswith("/cache "):
            p = Path(line.split(None, 1)[1].strip()).expanduser().resolve()
            if p.exists():
                n_m = deck.load_fact_cache(model, tok, p)
                print(f"Loaded & mounted {n_m} Oracle Cache facts into Memory B.")
            else:
                deck.fact_cache.save(p)
                print(f"Saved {len(deck.fact_cache)} Oracle Cache facts -> {p}")
            return True
        if line.startswith("/db "):
            arg = line.split(None, 1)[1].strip()
            p_db = deck.attach_db(None if arg in ("off", "close", "none") else arg)
            extra = ""
            if p_db and model is not None and getattr(model, "_bundle_avail", None):
                rc_p, exp_rc = getattr(model, "_bundle_router_cache_spec", (None, False))
                auto_sql = ensure_sql_cartridge_mounted(
                    model, model._bundle_avail,
                    lambda nm, fp: mount_bundle_cartridge(model, nm, fp, router_cache=rc_p, explicit_router_cache=exp_rc),
                )
                if auto_sql:
                    extra = f" (auto-mounted +{auto_sql})"
            print(f"SQLite DB: {p_db or 'detached'}{extra}")
            return True
        if cmd == "/exec":
            src = line.split(None, 1)[1] if " " in line else (extract_python_code(deck.last_assistant_text or (history[-1][1] if history else "")))
            sr = run_python_sandbox(src, require_os_isolation=True)
            status = "PASS" if sr.passed else str(sr.error_type)
            print(f"[sandbox: {status} ({sr.elapsed_ms:.1f}ms)] {sr.stdout or sr.error_msg or ''}")
            return True
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"[error] {exc}")
        return True
    return False
