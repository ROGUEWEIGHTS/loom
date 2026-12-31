# Depends on: __future__, typing, mlx.core.
# Provides: Pre-allocated step-grown KV cache (`StepKVCacheMLX`), O(1) hybrid ring buffer (`HybridRingSlotMLX`), multi-mode looped KV cache (`VResLoopKVCacheMLX` supporting `native`, `shared_exact`, `hybrid64_exact`, and `shared_layers`), and native-GQA Softmax1-exact attention (`sdpa_exact_mlx`).
"""Pre-allocated MLX KV cache and ROLM shared/hybrid history layouts for LoomVResLoop."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import mlx.core as mx


class StepKVCacheMLX:
    """Pre-allocated step-grown KV buffer with optional loop-specific NoPE/k-shift tap histories."""

    def __init__(self, step: int = 256) -> None:
        self.step, self.length = max(16, int(step)), 0
        self.keys: mx.array | None = None; self.values: mx.array | None = None
        self.q_hist: mx.array | None = None; self.k_hist: mx.array | None = None; self.ks_hist: mx.array | None = None

    def _ensure_cap(self, needed: int, k_ref: mx.array, v_ref: mx.array | None) -> None:
        cur_cap = 0 if self.keys is None else int(self.keys.shape[2])
        if needed <= cur_cap and (v_ref is None or self.values is not None): return
        new_cap = ((needed + self.step - 1) // self.step) * self.step
        b, h, _, d = k_ref.shape
        new_k = mx.zeros((b, h, new_cap, d), dtype=k_ref.dtype)
        if self.keys is not None and self.length > 0: new_k[..., : self.length, :] = self.keys[..., : self.length, :]
        self.keys = new_k
        if v_ref is not None:
            new_v = mx.zeros((b, h, new_cap, int(v_ref.shape[3])), dtype=v_ref.dtype)
            if self.values is not None and self.length > 0: new_v[..., : self.length, :] = self.values[..., : self.length, :]
            self.values = new_v

    def taps(self) -> tuple[mx.array | None, mx.array | None, mx.array | None]: return self.q_hist, self.k_hist, self.ks_hist
    def set_taps(self, q_hist: mx.array | None, k_hist: mx.array | None, ks_hist: mx.array | None) -> None: self.q_hist, self.k_hist, self.ks_hist = q_hist, k_hist, ks_hist

    def update_and_fetch(self, k_new: mx.array, v_new: mx.array | None, *, q_hist: mx.array | None = None, k_hist: mx.array | None = None, ks_hist: mx.array | None = None) -> tuple[mx.array, mx.array | None]:
        prev, end = self.length, self.length + int(k_new.shape[2])
        self._ensure_cap(end, k_new, v_new)
        self.keys[..., prev:end, :] = k_new
        if v_new is not None and self.values is not None: self.values[..., prev:end, :] = v_new
        self.length, self.q_hist, self.k_hist, self.ks_hist = end, q_hist, k_hist, ks_hist
        return self.keys[..., :end, :], (None if self.values is None else self.values[..., :end, :])

    def peek_or_commit(self, k_cur: mx.array, v_cur: mx.array | None, *, commit: bool) -> tuple[mx.array, mx.array | None]:
        if commit: return self.update_and_fetch(k_cur, v_cur, q_hist=self.q_hist, k_hist=self.k_hist, ks_hist=self.ks_hist)
        if self.length == 0 or self.keys is None: return k_cur, v_cur
        return mx.concatenate([self.keys[..., : self.length, :], k_cur], axis=2), (None if (v_cur is None or self.values is None) else mx.concatenate([self.values[..., : self.length, :], v_cur], axis=2))

    def clear_kv(self) -> None: self.keys, self.values, self.length = None, None, 0
    def truncate(self, keep_len: int) -> None: self.length = max(0, min(self.length, int(keep_len)))
    def snapshot(self) -> tuple[int, mx.array | None, mx.array | None, mx.array | None]: return (self.length, self.q_hist, self.k_hist, self.ks_hist)
    def restore(self, snap: tuple[int, mx.array | None, mx.array | None, mx.array | None]) -> None: self.length, self.q_hist, self.k_hist, self.ks_hist = snap

    def rollback(self, keep_len: int, drop: int) -> None:
        if drop > 0 and any(h is not None for h in (self.q_hist, self.k_hist, self.ks_hist)):
            raise ValueError("rollback() cannot rewind bounded NoPE/key-shift tap histories; use snapshot()/restore() instead")
        self.truncate(keep_len)

    def active_bytes(self) -> int:
        if self.keys is None or self.length == 0: return 0
        b, h, _, d = self.keys.shape
        return int(b * h * self.length * (d * self.keys.dtype.size + (0 if self.values is None else int(self.values.shape[3]) * self.values.dtype.size)))

    def allocated_bytes(self) -> int: return (0 if self.keys is None else int(self.keys.nbytes)) + (0 if self.values is None else int(self.values.nbytes))

    def _as_tuple(self) -> tuple[Any, ...]:
        kv, vv = (None if self.keys is None else self.keys[..., : self.length, :]), (None if self.values is None else self.values[..., : self.length, :])
        if self.ks_hist is not None: return (kv, vv, self.q_hist, self.k_hist, self.ks_hist)
        return (kv, vv, self.q_hist, self.k_hist) if (self.q_hist is not None or self.k_hist is not None) else (kv, vv)

    def __len__(self) -> int: return 5 if self.ks_hist is not None else (4 if (self.q_hist is not None or self.k_hist is not None) else 2)
    def __getitem__(self, idx: int | slice) -> Any: return self._as_tuple()[idx]


class HybridRingSlotMLX:
    """Fixed-capacity per-loop slot holding `n_sinks` real sinks + `n_recent` ring + 1 live token."""

    def __init__(self, n_sinks: int = 4, n_recent: int = 60) -> None:
        self.n_sinks, self.n_recent = max(0, int(n_sinks)), max(0, int(n_recent))
        self.local_cap, self.local_len, self.ring_pos = self.n_sinks + self.n_recent, 0, 0
        self.keys: mx.array | None = None; self.values: mx.array | None = None

    def _alloc(self, k_ref: mx.array, v_ref: mx.array) -> None:
        b, h, _, dk = k_ref.shape
        self.keys = mx.zeros((b, h, self.local_cap + 1, dk), dtype=k_ref.dtype)
        self.values = mx.zeros((b, h, self.local_cap + 1, int(v_ref.shape[3])), dtype=v_ref.dtype)

    def init_from_prefill(self, k_pre: mx.array, v_pre: mx.array) -> None:
        self._alloc(k_pre, v_pre)
        t_p = int(k_pre.shape[2])
        if t_p <= self.local_cap:
            self.keys[..., :t_p, :], self.values[..., :t_p, :], self.local_len, self.ring_pos = k_pre, v_pre, t_p, 0; return
        if self.n_sinks > 0:
            self.keys[..., : self.n_sinks, :], self.values[..., : self.n_sinks, :] = k_pre[..., : self.n_sinks, :], v_pre[..., : self.n_sinks, :]
        if self.n_recent > 0:
            self.keys[..., self.n_sinks : self.local_cap, :] = k_pre[..., t_p - self.n_recent : t_p, :]
            self.values[..., self.n_sinks : self.local_cap, :] = v_pre[..., t_p - self.n_recent : t_p, :]
        self.local_len, self.ring_pos = self.local_cap, 0

    def write_live_and_fetch(self, k_cur: mx.array, v_cur: mx.array) -> tuple[mx.array, mx.array]:
        if self.keys is None or self.values is None:
            self._alloc(k_cur, v_cur)
        slot = self.local_len
        self.keys[..., slot : slot + 1, :] = k_cur
        self.values[..., slot : slot + 1, :] = v_cur
        return self.keys[..., : slot + 1, :], self.values[..., : slot + 1, :]

    def oldest_for_promotion(self) -> tuple[mx.array, mx.array]:
        idx = (self.n_sinks + self.ring_pos) if self.n_recent > 0 else self.local_cap
        return self.keys[..., idx : idx + 1, :], self.values[..., idx : idx + 1, :]

    def advance_after_commit(self) -> None:
        if self.local_len < self.local_cap:
            self.local_len += 1
            return
        if self.n_recent > 0:
            idx = self.n_sinks + self.ring_pos
            self.keys[..., idx : idx + 1, :] = self.keys[..., self.local_cap : self.local_cap + 1, :]
            self.values[..., idx : idx + 1, :] = self.values[..., self.local_cap : self.local_cap + 1, :]
            self.ring_pos = (self.ring_pos + 1) % self.n_recent

    def active_bytes(self) -> int:
        if self.keys is None or self.values is None or self.local_len == 0:
            return 0
        b, h, _, dk = self.keys.shape
        dv = int(self.values.shape[3])
        return int(b * h * self.local_len * (dk * self.keys.dtype.size + dv * self.values.dtype.size))

    def allocated_bytes(self) -> int:
        return (0 if self.keys is None else int(self.keys.nbytes)) + (0 if self.values is None else int(self.values.nbytes))


class VResLoopKVCacheMLX:
    """Looped KV cache supporting exact native, final-pass shared (`48 MiB`), and hybrid-64 (`49.1 MiB`) modes."""

    def __init__(
        self,
        n_core: int,
        k_loops: int,
        *,
        kv_mode: str = "native",
        shared_layers: tuple[int, ...] | None = None,
        n_sinks: int = 4,
        n_recent: int = 60,
        step: int = 256,
        use_legacy_concat: bool = False,
    ) -> None:
        if kv_mode not in ("native", "shared_exact", "hybrid64_exact"):
            raise ValueError(f"Unknown kv_mode={kv_mode!r}")
        self.offset, self.n_core, self.k_loops = 0, int(n_core), int(k_loops)
        self.kv_mode = kv_mode
        self.n_sinks, self.n_recent, self.step = int(n_sinks), int(n_recent), int(step)
        self.use_legacy_concat = bool(use_legacy_concat)
        if kv_mode == "native":
            self.shared_layers: tuple[int, ...] = ()
        elif shared_layers is None:
            self.shared_layers = tuple(range(self.n_core))
        else:
            self.shared_layers = tuple(sorted({int(i) for i in shared_layers if 0 <= int(i) < self.n_core}))
        self._shared_set = frozenset(self.shared_layers)
        if self.has_shared_layers and self.use_legacy_concat:
            raise ValueError("use_legacy_concat=True is incompatible with shared_exact/hybrid64_exact kv_mode")
        self.prelude: list[Any] = [None, None]
        self.core: list[list[Any]] = [[None] * self.n_core for _ in range(self.k_loops)]
        self.shared_core: list[StepKVCacheMLX | None] = [None] * self.n_core
        self.hybrid_local: list[list[HybridRingSlotMLX | None]] = [[None] * self.n_core for _ in range(self.k_loops)]
        self.core_v: list[mx.array | None] = [None] * self.n_core
        self.exit_layers: list[Any] = [None, None]
        self.mem_b_pool_hist: mx.array | None = None
        self.rewind_extra: int = 0
        self._prefill_converted: bool = False

    def snapshot(self) -> dict[str, Any]:
        """O(1) transactional checkpoint of KV lengths and tap histories (native KV mode only)."""
        if self.has_shared_layers: raise ValueError("snapshot() is only supported in kv_mode='native'")
        def _sn(s: Any) -> Any: return s.snapshot() if isinstance(s, StepKVCacheMLX) else s
        return {
            "offset": self.offset, "mem_b_pool_hist": self.mem_b_pool_hist,
            "prelude": [_sn(s) for s in self.prelude], "exit_layers": [_sn(s) for s in self.exit_layers],
            "core": [[_sn(s) for s in row] for row in self.core],
            "core_v_len": [None if v is None else int(v.shape[2]) for v in self.core_v],
        }

    def restore(self, snap: dict[str, Any]) -> None:
        if self.has_shared_layers: raise ValueError("restore() is only supported in kv_mode='native'")
        def _rs(slot: Any, sv: Any) -> Any:
            if isinstance(slot, StepKVCacheMLX) and isinstance(sv, tuple) and len(sv) == 4 and isinstance(sv[0], int):
                slot.restore(sv); return slot
            return sv
        self.prelude = [_rs(self.prelude[i], snap["prelude"][i]) for i in range(len(self.prelude))]
        self.exit_layers = [_rs(self.exit_layers[i], snap["exit_layers"][i]) for i in range(len(self.exit_layers))]
        for li in range(len(self.core)):
            for ci in range(len(self.core[li])): self.core[li][ci] = _rs(self.core[li][ci], snap["core"][li][ci])
        for ci, vl in enumerate(snap["core_v_len"]):
            if self.core_v[ci] is not None: self.core_v[ci] = None if vl is None else self.core_v[ci][:, :, :vl, :]
        self.mem_b_pool_hist, self.offset = snap["mem_b_pool_hist"], int(snap["offset"])

    def rollback(self, keep_len: int) -> None:
        if self.has_shared_layers: raise ValueError("rollback() is only supported in kv_mode='native'")
        keep = max(0, min(self.offset, int(keep_len)))
        drop = self.offset - keep
        if drop <= 0: return
        # Preflight ALL slots before mutating any slot (atomic rollback guard, Astra Pass-3)
        if self.mem_b_pool_hist is not None:
            raise ValueError("rollback() cannot rewind bounded Memory-B pooling history; use snapshot()/restore() instead")
        all_slots = list(self.prelude) + list(self.exit_layers) + [s for row in self.core for s in row]
        for slot in all_slots:
            if isinstance(slot, StepKVCacheMLX) and any(h is not None for h in (slot.q_hist, slot.k_hist, slot.ks_hist)):
                raise ValueError("rollback() cannot rewind bounded NoPE/key-shift tap histories; use snapshot()/restore() instead")
            if isinstance(slot, tuple) and len(slot) > 2 and any(x is not None for x in slot[2:]):
                raise ValueError("rollback() cannot rewind bounded NoPE/key-shift tap histories; use snapshot()/restore() instead")
        def _rb(slot: Any) -> Any:
            if slot is None: return None
            if isinstance(slot, StepKVCacheMLX): slot.rollback(keep, drop); return slot
            return (slot[0][:, :, :keep, :], (None if slot[1] is None else slot[1][:, :, :keep, :]), *slot[2:])
        self.prelude = [_rb(s) for s in self.prelude]
        self.exit_layers = [_rb(s) for s in self.exit_layers]
        for li in range(len(self.core)):
            for ci in range(len(self.core[li])): self.core[li][ci] = _rb(self.core[li][ci])
        for ci, vs in enumerate(self.core_v):
            if vs is not None: self.core_v[ci] = vs[:, :, :keep, :]
        self.offset = keep

    @property
    def has_shared_layers(self) -> bool:
        return bool(self._shared_set) and self.kv_mode != "native"

    def is_layer_shared(self, ci: int) -> bool:
        return (ci in self._shared_set) and self.kv_mode != "native"

    def get_core_taps(self, li: int, ci: int) -> tuple[mx.array | None, mx.array | None, mx.array | None]:
        st = self.core[li][ci]
        if st is None:
            return None, None, None
        if isinstance(st, StepKVCacheMLX):
            return st.taps()
        qh = st[2] if len(st) >= 4 else None
        kh = st[3] if len(st) >= 4 else None
        ks = st[4] if len(st) >= 5 else None
        return qh, kh, ks

    def fetch_shared_core_kv(
        self,
        li: int,
        ci: int,
        k_cur: mx.array,
        v_cur: mx.array,
        *,
        q_hist: mx.array | None,
        k_hist: mx.array | None,
        ks_hist: mx.array | None,
        is_final_loop: bool,
    ) -> tuple[mx.array, mx.array]:
        """Serve exact shared/hybrid KV during decode (`offset > 0`, `t_q == 1`) with zero future leakage."""
        slot = self.core[li][ci]
        if not isinstance(slot, StepKVCacheMLX):
            slot = StepKVCacheMLX(step=self.step)
            self.core[li][ci] = slot
        slot.set_taps(q_hist, k_hist, ks_hist)

        if self.kv_mode == "shared_exact":
            sh = self.shared_core[ci]
            if sh is None:
                sh = StepKVCacheMLX(step=self.step)
                self.shared_core[ci] = sh
            k_full, v_full = sh.peek_or_commit(k_cur, v_cur, commit=is_final_loop)
            return k_full, v_full

        # hybrid64_exact: combine shared_distant (final-pass) + loop-specific (4 sinks + 60 recent + live cur)
        hr = self.hybrid_local[li][ci]
        if hr is None:
            hr = HybridRingSlotMLX(n_sinks=self.n_sinks, n_recent=self.n_recent)
            self.hybrid_local[li][ci] = hr
        k_loc, v_loc = hr.write_live_and_fetch(k_cur, v_cur)
        sh = self.shared_core[ci]
        if sh is not None and sh.length > 0 and sh.keys is not None and sh.values is not None:
            k_full = mx.concatenate([sh.keys[..., : sh.length, :], k_loc], axis=2)
            v_full = mx.concatenate([sh.values[..., : sh.length, :], v_loc], axis=2)
            return k_full, v_full
        return k_loc, v_loc

    def convert_prefill_boundary(self, k_steps: int) -> None:
        """Convert native per-loop prefill core KV into final-pass shared or hybrid-64 layout at decode boundary."""
        if not self.has_shared_layers or self._prefill_converted:
            return
        final_li = k_steps - 1
        local_cap = self.n_sinks + self.n_recent
        for ci in self.shared_layers:
            fin = self.core[final_li][ci]
            if not isinstance(fin, StepKVCacheMLX) or fin.keys is None or fin.values is None:
                continue
            t_p = fin.length
            if self.kv_mode == "shared_exact":
                sh = StepKVCacheMLX(step=self.step)
                sh.keys, sh.values, sh.length = fin.keys, fin.values, t_p
                self.shared_core[ci] = sh
                for li in range(k_steps):
                    st = self.core[li][ci]
                    if isinstance(st, StepKVCacheMLX):
                        st.clear_kv()
            elif self.kv_mode == "hybrid64_exact":
                sh = StepKVCacheMLX(step=self.step)
                if t_p > local_cap:
                    sh.update_and_fetch(
                        fin.keys[..., self.n_sinks : t_p - self.n_recent, :],
                        fin.values[..., self.n_sinks : t_p - self.n_recent, :],
                    )
                self.shared_core[ci] = sh
                for li in range(k_steps):
                    st = self.core[li][ci]
                    if isinstance(st, StepKVCacheMLX) and st.keys is not None and st.values is not None:
                        hr = HybridRingSlotMLX(n_sinks=self.n_sinks, n_recent=self.n_recent)
                        hr.init_from_prefill(st.keys[..., :t_p, :], st.values[..., :t_p, :])
                        self.hybrid_local[li][ci] = hr
                        st.clear_kv()
        self._prefill_converted = True

    def commit_decode_step(self, k_steps: int) -> None:
        """Promote aged-out final-pass entry and advance ring pointers after all `k_steps` loops finish a token."""
        if self.kv_mode != "hybrid64_exact" or not self.has_shared_layers:
            return
        final_li = k_steps - 1
        for ci in self.shared_layers:
            hr_fin = self.hybrid_local[final_li][ci]
            if hr_fin is None:
                continue
            if hr_fin.local_len == hr_fin.local_cap:
                k_age, v_age = hr_fin.oldest_for_promotion()
                sh = self.shared_core[ci]
                if sh is None:
                    sh = StepKVCacheMLX(step=self.step)
                    self.shared_core[ci] = sh
                sh.update_and_fetch(k_age, v_age)
            for li in range(k_steps):
                hr = self.hybrid_local[li][ci]
                if hr is not None:
                    hr.advance_after_commit()

    def estimate_kv_bytes(self) -> dict[str, int]:
        """Exact active and allocated KV byte accounting across prelude, core, shared, hybrid, and exit."""
        def _sb(slot: Any, alloc: bool) -> int:
            if slot is None: return 0
            if isinstance(slot, StepKVCacheMLX): return slot.allocated_bytes() if alloc else slot.active_bytes()
            return (0 if slot[0] is None else int(slot[0].nbytes)) + (0 if slot[1] is None else int(slot[1].nbytes))

        ap, ac = sum(_sb(s, False) for s in self.prelude), sum(_sb(s, False) for row in self.core for s in row)
        ash, ah = sum(_sb(s, False) for s in self.shared_core), sum(0 if s is None else s.active_bytes() for row in self.hybrid_local for s in row)
        ae = sum(_sb(s, False) for s in self.exit_layers)
        lp, lc = sum(_sb(s, True) for s in self.prelude), sum(_sb(s, True) for row in self.core for s in row)
        lsh, lh = sum(_sb(s, True) for s in self.shared_core), sum(0 if s is None else s.allocated_bytes() for row in self.hybrid_local for s in row)
        le = sum(_sb(s, True) for s in self.exit_layers)
        return {
            "active_total": ap + ac + ash + ah + ae, "allocated_total": lp + lc + lsh + lh + le,
            "active_prelude": ap, "active_core_per_loop": ac, "active_core_shared": ash,
            "active_core_hybrid_local": ah, "active_exit": ae,
        }


FORCE_MANUAL_SDPA_FOR_GRAD: bool = False

@contextmanager
def differentiable_sdpa(enabled: bool = True) -> Iterator[None]:
    """Exception-safe context manager enabling differentiable manual Softmax1 SDPA during MLX VJP."""
    global FORCE_MANUAL_SDPA_FOR_GRAD
    prev = FORCE_MANUAL_SDPA_FOR_GRAD; FORCE_MANUAL_SDPA_FOR_GRAD = bool(enabled)
    try: yield
    finally: FORCE_MANUAL_SDPA_FOR_GRAD = prev

def sdpa_exact_mlx(
    q: mx.array, k: mx.array, v: mx.array, *, scale: float, offset: int, t_q: int,
    crossed_gqa: bool = False, crossed_v_idx: mx.array | None = None,
    sink_logit: mx.array | None = None, use_legacy_manual: bool = False,
) -> mx.array:
    """Exact native-GQA Softmax1 SDPA (or differentiable manual path when `use_legacy_manual` / `FORCE_MANUAL_SDPA_FOR_GRAD`)."""
    n_q, n_kv = int(q.shape[1]), int(k.shape[1])
    n_rep = n_q // n_kv
    if not (use_legacy_manual or FORCE_MANUAL_SDPA_FOR_GRAD):
        if crossed_gqa and n_rep > 1:
            idx = crossed_v_idx if crossed_v_idx is not None else mx.array([h % n_kv for h in range(n_q)], dtype=mx.int32)
            k_in, v_in = mx.repeat(k, n_rep, axis=1), mx.take(v, idx, axis=1)
        else: k_in, v_in = k, v
        sinks = None if sink_logit is None else sink_logit.reshape(-1).astype(q.dtype)
        return mx.fast.scaled_dot_product_attention(q, k_in, v_in, scale=scale, mask=("causal" if t_q > 1 else None), sinks=sinks)
    if n_rep > 1:
        k_e = mx.repeat(k, n_rep, axis=1)
        idx = crossed_v_idx if crossed_v_idx is not None else mx.array([h % n_kv for h in range(n_q)], dtype=mx.int32)
        v_e = mx.take(v, idx, axis=1) if crossed_gqa else mx.repeat(v, n_rep, axis=1)
    else: k_e, v_e = k, v
    scores = (q.astype(mx.float32) @ k_e.astype(mx.float32).swapaxes(-2, -1)) * scale
    if t_q > 1:
        q_pos, k_pos = mx.arange(offset, offset + t_q)[:, None], mx.arange(0, int(k.shape[2]))[None, :]
        scores = scores + mx.where(k_pos <= q_pos, 0.0, -1e9)[None, None, :, :]
    if sink_logit is not None:
        sink = mx.broadcast_to(sink_logit.astype(mx.float32), (int(q.shape[0]), n_q, t_q, 1))
        attn = mx.softmax(mx.concatenate([scores, sink], axis=-1), axis=-1, precise=True)[:, :, :, :-1]
    else: attn = mx.softmax(scores, axis=-1, precise=True)
    return (attn @ v_e.astype(mx.float32)).astype(q.dtype)
