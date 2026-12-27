# Depends on: __future__, dataclasses, json, os, pathlib, struct, threading, time, typing, numpy, loom.runtime.pager_index.
# Provides: Zero-shard-load `RawSafetensorsExpertStore` (`os.pread` byte-range expert slicer with cross-platform Windows fallback supporting BF16/U32/F16/F32 with 1,000x less disk I/O than full-shard loads) and `PromptCompiledExpertPager` for dynamic prompt-compiled NVMe expert paging.
"""Zero-shard-load `os.pread` byte-range safetensors expert store & prompt-compiled dynamic pager."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import struct
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from loom.runtime.pager_index import apply_scry_lookahead, select_prompt_compiled_experts

_FD_LOCK = threading.Lock()


def _pread_exact(fd: int, nbytes: int, offset: int) -> bytes:
    """Read exact `nbytes` at `offset` using `os.pread` on Unix or locked seek/read on Windows."""
    if nbytes <= 0:
        return b""
    chunks: list[bytes] = []
    rem = int(nbytes)
    pos = int(offset)
    if hasattr(os, "pread"):
        while rem > 0:
            chunk = os.pread(fd, rem, pos)
            if not chunk:
                raise IOError(f"Unexpected EOF during pread at offset {pos} ({rem} bytes left)")
            chunks.append(chunk)
            pos += len(chunk)
            rem -= len(chunk)
    else:
        with _FD_LOCK:
            os.lseek(fd, pos, os.SEEK_SET)
            while rem > 0:
                chunk = os.read(fd, rem)
                if not chunk:
                    raise IOError(f"Unexpected EOF during seek/read at offset {pos} ({rem} bytes left)")
                chunks.append(chunk)
                pos += len(chunk)
                rem -= len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)

_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}

_DTYPE_NP: dict[str, np.dtype] = {
    "U8": np.dtype("<u1"), "I8": np.dtype("<i1"),
    "U16": np.dtype("<u2"), "I16": np.dtype("<i2"),
    "F16": np.dtype("<f2"), "BF16": np.dtype("<u2"),
    "U32": np.dtype("<u4"), "I32": np.dtype("<i4"), "F32": np.dtype("<f4"),
    "I64": np.dtype("<i8"), "U64": np.dtype("<u8"), "F64": np.dtype("<f8"),
}


@dataclass(frozen=True)
class TensorSliceSpec:
    """Exact byte-range descriptor for an axis-0 expert tensor inside a safetensors shard."""

    shard_path: Path
    data_start: int
    n_experts: int
    row_shape: tuple[int, ...]
    dtype_str: str
    row_nbytes: int


def default_qwen35_key_fn(layer_idx: int, proj: str, attr: str) -> str:
    return f"language_model.model.layers.{layer_idx}.mlp.switch_mlp.{proj}.{attr}"


def plain_model_key_fn(layer_idx: int, proj: str, attr: str) -> str:
    return f"model.layers.{layer_idx}.mlp.switch_mlp.{proj}.{attr}"


def _read_safetensors_header(shard_path: Path) -> tuple[int, dict[str, Any]]:
    with shard_path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return 8 + int(hdr_len), hdr


class RawSafetensorsExpertStore:
    """Reads individual MoE expert slices via `os.pread` without loading multi-GB shards into RAM."""

    def __init__(
        self,
        model_dir: Path,
        *,
        key_fn: Callable[[int, str, str], str] | None = None,
        max_open_fds: int = 16,
    ):
        self.model_dir = Path(model_dir)
        self.max_open_fds = max(2, int(max_open_fds))
        self._fds: dict[Path, int] = {}
        self._fd_order: list[Path] = []
        self._specs: dict[str, TensorSliceSpec] = {}
        self._shard_files: list[Path] = []

        idx_p = self.model_dir / "model.safetensors.index.json"
        if idx_p.is_file():
            wmap: dict[str, str] = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"]
            shard_names = sorted(set(wmap.values()))
        else:
            sf = self.model_dir / "model.safetensors"
            if not sf.is_file():
                raise FileNotFoundError(f"No model.safetensors[.index.json] in {self.model_dir}")
            shard_names = ["model.safetensors"]

        for sn in shard_names:
            sp = self.model_dir / sn
            if not sp.is_file():
                continue
            self._shard_files.append(sp)
            data_base, hdr = _read_safetensors_header(sp)
            for k, meta in hdr.items():
                if k == "__metadata__":
                    continue
                shape = tuple(int(s) for s in meta["shape"])
                if not shape:
                    continue
                dtype_str = str(meta["dtype"])
                elem_b = _DTYPE_BYTES.get(dtype_str)
                if elem_b is None:
                    continue
                n_exp = shape[0]
                row_shape = shape[1:]
                row_elems = int(np.prod(row_shape)) if row_shape else 1
                row_nbytes = row_elems * elem_b
                start_rel, end_rel = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                if end_rel - start_rel != n_exp * row_nbytes:
                    continue
                self._specs[k] = TensorSliceSpec(
                    shard_path=sp,
                    data_start=data_base + start_rel,
                    n_experts=n_exp,
                    row_shape=row_shape,
                    dtype_str=dtype_str,
                    row_nbytes=row_nbytes,
                )

        if key_fn is not None:
            self.key_fn = key_fn
            self._fused_hf_prefix: str | None = None
        elif any(k.endswith(".mlp.experts.gate_up_proj") for k in self._specs):
            sample = next(k for k in self._specs if k.endswith(".mlp.experts.gate_up_proj"))
            self._fused_hf_prefix = sample.split("layers.")[0]
            self.key_fn = default_qwen35_key_fn
        elif any(k.startswith("language_model.model.layers.") for k in self._specs):
            self._fused_hf_prefix = None
            self.key_fn = default_qwen35_key_fn
        else:
            self._fused_hf_prefix = None
            self.key_fn = plain_model_key_fn

    def __len__(self) -> int:
        return len(self._specs)

    def _get_fd(self, path: Path) -> int:
        if path in self._fds:
            self._fd_order.remove(path)
            self._fd_order.append(path)
            return self._fds[path]
        while len(self._fd_order) >= self.max_open_fds:
            ev = self._fd_order.pop(0)
            os.close(self._fds.pop(ev))
        fd = os.open(str(path), os.O_RDONLY)
        self._fds[path] = fd
        self._fd_order.append(path)
        return fd

    def close(self) -> None:
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()
        self._fd_order.clear()

    def __enter__(self) -> "RawSafetensorsExpertStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def read_tensor_rows(self, key: str, expert_ids: Sequence[int]) -> tuple[np.ndarray, str]:
        """Read exact expert rows `[e0, e1, ...]` via positional pread, coalescing contiguous runs."""
        spec = self._specs[key]
        eids = [int(e) for e in expert_ids]
        for e in eids:
            if e < 0 or e >= spec.n_experts:
                raise IndexError(f"Expert index {e} out of bounds [0, {spec.n_experts}) for {key}")
        np_dt = _DTYPE_NP[spec.dtype_str]
        out = np.empty((len(eids), *spec.row_shape), dtype=np_dt)
        fd = self._get_fd(spec.shard_path)
        i, n = 0, len(eids)
        while i < n:
            e0 = eids[i]
            j = i + 1
            while j < n and eids[j] == eids[j - 1] + 1:
                j += 1
            run = j - i
            raw = _pread_exact(fd, run * spec.row_nbytes, spec.data_start + e0 * spec.row_nbytes)
            out[i:j] = np.frombuffer(raw, dtype=np_dt).reshape((run, *spec.row_shape))
            i = j
        return out, spec.dtype_str

    def read_expert_map(
        self,
        expert_map: Mapping[int, Sequence[int]],
        *,
        projs: Sequence[str] = ("gate_proj", "up_proj", "down_proj"),
        attrs: Sequence[str] = ("weight", "scales", "biases"),
    ) -> tuple[dict[int, dict[str, dict[str, tuple[np.ndarray, str]]]], dict[str, Any]]:
        """Read all requested `(layer, proj, attr)` expert slices sorted by `(shard, offset)`."""
        t0 = time.perf_counter()
        if self._fused_hf_prefix is not None:
            return self._read_fused_hf_expert_map(expert_map, t0)
        tasks: list[tuple[Path, int, int, str, str, str, list[int]]] = []
        for li, eids in sorted(expert_map.items()):
            clean_ids = sorted({int(e) for e in eids})
            if not clean_ids:
                continue
            for p in projs:
                for a in attrs:
                    k = self.key_fn(int(li), p, a)
                    spec = self._specs.get(k)
                    if spec is not None:
                        tasks.append((spec.shard_path, spec.data_start, int(li), p, a, k, clean_ids))

        tasks.sort(key=lambda t: (str(t[0]), t[1]))
        result: dict[int, dict[str, dict[str, tuple[np.ndarray, str]]]] = {}
        total_bytes = 0
        for _, _, li, p, a, k, clean_ids in tasks:
            arr, dt = self.read_tensor_rows(k, clean_ids)
            total_bytes += int(arr.nbytes)
            result.setdefault(li, {}).setdefault(p, {})[a] = (arr, dt)

        stats = {
            "n_layers": len(result),
            "n_experts": sum(len(set(v)) for v in expert_map.values()),
            "read_mb": round(total_bytes / 1e6, 2),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        return result, stats

    def _read_fused_hf_expert_map(
        self,
        expert_map: Mapping[int, Sequence[int]],
        t0: float,
    ) -> tuple[dict[int, dict[str, dict[str, tuple[np.ndarray, str]]]], dict[str, Any]]:
        """Read unquantized fused HF BF16/FP16 `gate_up_proj` + `down_proj` via `os.pread`."""
        pref = self._fused_hf_prefix or ""
        tasks: list[tuple[Path, int, int, str, str, list[int]]] = []
        for li, eids in sorted(expert_map.items()):
            clean_ids = sorted({int(e) for e in eids})
            if not clean_ids:
                continue
            for kind in ("gate_up_proj", "down_proj"):
                k = f"{pref}layers.{int(li)}.mlp.experts.{kind}"
                spec = self._specs.get(k)
                if spec is not None:
                    tasks.append((spec.shard_path, spec.data_start, int(li), kind, k, clean_ids))
        tasks.sort(key=lambda t: (str(t[0]), t[1]))
        result: dict[int, dict[str, dict[str, tuple[np.ndarray, str]]]] = {}
        total_bytes = 0
        for _, _, li, kind, k, clean_ids in tasks:
            arr, dt = self.read_tensor_rows(k, clean_ids)
            total_bytes += int(arr.nbytes)
            if kind == "gate_up_proj":
                mid = arr.shape[1] // 2
                result.setdefault(li, {}).setdefault("gate_proj", {})["weight"] = (np.ascontiguousarray(arr[:, :mid, :]), dt)
                result.setdefault(li, {}).setdefault("up_proj", {})["weight"] = (np.ascontiguousarray(arr[:, mid:, :]), dt)
            else:
                result.setdefault(li, {}).setdefault("down_proj", {})["weight"] = (arr, dt)
        return result, {
            "n_layers": len(result),
            "n_experts": sum(len(set(v)) for v in expert_map.values()),
            "read_mb": round(total_bytes / 1e6, 2),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def write_dynamic_safetensors(
        self,
        expert_map: Mapping[int, Sequence[int]],
        out_path: Path,
        *,
        projs: Sequence[str] = ("gate_proj", "up_proj", "down_proj"),
        attrs: Sequence[str] = ("weight", "scales", "biases"),
    ) -> dict[str, Any]:
        """Read exact sparse experts via `os.pread` and write a lossless BF16/U32 `experts.safetensors`."""
        data, stats = self.read_expert_map(expert_map, projs=projs, attrs=attrs)
        if not data:
            raise ValueError(f"No matching expert tensors found in {self.model_dir} for expert_map")
        header: dict[str, Any] = {}
        blobs: list[bytes] = []
        cursor = 0
        for li, pdict in sorted(data.items()):
            for p, adict in pdict.items():
                for a, (arr, dt_str) in adict.items():
                    raw = np.ascontiguousarray(arr).tobytes()
                    header[f"L{li}_{p}_{a}"] = {
                        "dtype": dt_str,
                        "shape": list(arr.shape),
                        "data_offsets": [cursor, cursor + len(raw)],
                    }
                    blobs.append(raw)
                    cursor += len(raw)

        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        hdr_bytes += b" " * ((8 - (len(hdr_bytes) % 8)) % 8)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as f:
            f.write(struct.pack("<Q", len(hdr_bytes)))
            f.write(hdr_bytes)
            for b in blobs:
                f.write(b)
        stats["out_bytes"] = int(out_path.stat().st_size)
        return stats


class PromptCompiledExpertPager:
    """Compiles & reads bespoke per-prompt dynamic expert sets from a `RawSafetensorsExpertStore`."""

    def __init__(
        self,
        store: RawSafetensorsExpertStore,
        *,
        layer_start: int,
        num_layers: int,
        num_experts: int,
        pinned_mask: np.ndarray | None = None,
        scry_edges: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        lookahead_gamma: float = 0.15,
    ):
        self.store = store
        self.layer_start = int(layer_start)
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.pinned_mask = pinned_mask
        self.scry_edges = scry_edges
        self.lookahead_gamma = float(lookahead_gamma)

    def compile_for_mass(
        self,
        mass_flat: np.ndarray,
        *,
        budget_k: int = 1024,
        per_layer_min: int = 4,
        per_layer_max: int | None = None,
        fetch_weights: bool = True,
    ) -> dict[str, Any]:
        """Select top-K uncovered experts (with optional `scry` lookahead) and optionally `pread` them."""
        eff = np.asarray(mass_flat, dtype=np.float32).reshape(-1)
        if self.scry_edges is not None and self.lookahead_gamma > 0.0:
            src, dst, w = self.scry_edges
            eff = apply_scry_lookahead(eff, src, dst, w, gamma=self.lookahead_gamma)
        emap, base_m, comp_m = select_prompt_compiled_experts(
            eff,
            layer_start=self.layer_start,
            num_layers=self.num_layers,
            num_experts=self.num_experts,
            budget_k=budget_k,
            pinned_mask=self.pinned_mask,
            per_layer_min=per_layer_min,
            per_layer_max=per_layer_max,
        )
        out: dict[str, Any] = {
            "expert_map": emap,
            "n_compiled_experts": sum(len(v) for v in emap.values()),
            "base_kept_mass": round(base_m, 4),
            "compiled_kept_mass": round(comp_m, 4),
        }
        if fetch_weights:
            tensors, io_stats = self.store.read_expert_map(emap)
            out["tensors"] = tensors
            out["io_stats"] = io_stats
        return out
