# Loom Package Manifest (`schema_version = "1.0"`) & Runtime Specification (`v1.1`)

All Loom packages are plain directories containing a human-readable `manifest.json` and binary tensor files (`.safetensors` or `.npz`; **pickle is strictly forbidden**). Every binary file is verified by byte size and SHA-256 digest in `manifest.json`.

---

## 1. Four Independently Cacheable Packages

| Package | Directory | Typical Size | Purpose |
|---|---|---:|---|
| **LoomCore OS** | `LoomCore-*/` | `1.64 GB` (SU-01) · `2.84 GB` (Qwen4) · `5.52 GB` (397B) · `12.32 GB` (DeepSeek-V4.1) | Connected structural OS (`DeltaNet/QSA/4-HC`, 60L Hybrid MoE, 48L Qwen3-MoE, or 4-mHC MXFP8 DeepSeek-V4.1) + optional `L00` verbatim tape forge. Auto-detected from `config.json` by `loom.runtime.arch.detect_core_arch`. |
| **Plato's Key** | `*.loomkey/` | `54–96 MB` (FP16) · **`14.7 MB`** (SVD-600) | Per-bus ridge linear map (`W_key`, `W_scale`) or low-rank SVD-compressed factors (`U_r`, `Vt_r`, `U_scale`, `Vt_scale` via `loom compress-key`) projecting host taps onto donor buses at `L_cut`. |
| **Knowledge Cartridge** | `*.loomcart/` | `906 MB` (`k=512` Q4) · `~2.1–5.2 GB` (BF16) · `~253 MB` delta | Sparse routed expert weights (`experts.safetensors`), mandatory routing policy (`zero_masked`, `renorm_if_hit`, `kept_mass`, `shrinkage_renorm`), strict `discovery_mechanism` enum, disjoint `control_map`, and SHA-256 digests. |
| **Native Looped Bundle** | `Loom-Core-*/` (`kind="loom_native"`) | `1.25 GiB` (FP32) · `310–325 MB` (`GeoQ4`) + `~15 MiB` carts + `65 KiB` cones | From-scratch contractive looped `LoomVResLoop` (`v1.1–v1.6`) core + packed cartridges (`dense_balsort`, `tucker_swiglu`, `tucker_1leg`, `shared_read_atlas`, `dense_fp32` sidecars), optional `manifest.json["packs"]`, single `cartridges/router_cache*.npz`, 5 `cones/silicon_*_cone*.npz`, and optional `memory_b/` fact banks verified by `loom.native.bundle` (`loom native inspect <bundle> --verify`). |

---

## 2. Strict `discovery_mechanism` Enum (Truth in Naming)

`loom.pack.schema.validate_discovery_mechanism` requires every `.loomcart/manifest.json` to declare a top-level `"discovery_mechanism"` from this closed set:

| Value | Exact Meaning |
|---|---|
| `static_scry_3d_dc` | Zero-prompt, zero-text 3D weight geometry + per-layer DC-cleaned static cross-layer circuit graph (`A_rw_dc` + `A_cf_dc`, dense or `28,672E` sparse). |
| `static_scry_3d` | Zero-prompt, zero-text 3D weight geometry + uncleaned static circuit graph. |
| `static_scry_3d_blind` | Zero-prompt orthogonal-peeled unsupervised spectral + Louvain community discovery on static 3D weights. |
| `manifold_scry_3d` | Unstructured natural raw `.txt` paragraphs run strictly through Standalone `LoomCore` OS (**0 Q&A templates, 0 donor forward passes**) projected onto the cached static `scry` 3D Atlas + `A_rw_dc`/`A_cf_dc` diffusion. |
| `wavefront_scry_3d` | Unstructured natural raw `.txt` paragraphs via layer-by-layer `os.pread` Wavefront Cascade + Quiver Conduits + unsupervised `Simplex^2` token weighting + Base-Glue exclusion (**0 Q&A templates, 0 full-donor loads**). |
| `prompt_rms_baseline` | Explicitly-labeled comparator harvested via forward-pass activation RMS on few-shot prompts through the full donor model. |
| `unstructured_router_only_baseline` | Explicitly-labeled ablation/baseline selecting experts strictly from unstructured-text router top-k probabilities without `scry` 3D geometry. |
| `random_ctrl` | Layer-matched strictly disjoint random expert set for built-in causal falsification. |

Legacy or misleading labels (e.g., `"dual_phase_scry"`) are rejected by `loom verify` and `validate_package`.

---

## 3. Wiring & Cross-Donor Routing Laws

### 3.1 4-Bus Hybrid Donors (`split_bus`, e.g. Qwen4-35B-A3B)
1. **Host Tap Capture & Alignment:** Capture host layers at `tap_layers`, align across unrelated tokenizers via exact character-end boundaries (`align_prompt_tokens_by_char`), and project through `.loomkey` to `[s0, s1, s2]`.
2. **Verbatim Tape (`L00`):** Run `embed_tokens + L00` on donor token IDs to forge `s3`.
3. **Connected Back-Half + `zero_masked` Gating:** Run `LoomCore L_cut..L_end` with untouched router probabilities and exact `0.0` for unmounted experts. Multiple cartridges compose via associative set union `S_A ∪ S_B`.

### 3.2 Cross-Donor Generalization Laws
- **1-Stream `Embed + Delta` Law (`Nemotron-3`, `Qwen3.5-397B`):** Fit `.loomkey` to predict `(h_cut - h_L00)` and reconstruct `h_cut = h_L00 + (x_host @ W_delta)` (or `(x_host @ U_r) @ Vt_r` for SVD keys).
- **Post-Norm `kept_mass` Law (`Gemma-4-26B`):** Multiply post-norm sparse MoE output by `kept_mass = sum(w_kept) / sum(w_orig)`.
- **No-Shared-Expert `renorm_if_hit` Law (`gpt-oss-120b`):** Renormalize surviving top-k weights only when at least one mounted expert is hit.

---

## 4. Lossless Delta Packing, Auto-Paging & Zero-Shard-Load NVMe Paging

- **Base-Glue + Delta (`delta_of`):** `loom.pack.delta` factors redundant mid-depth glue into one shared `base_glue.loomcart/` plus per-domain deltas carrying `delta_of`, `delta_base_sha256`, and `base_expert_map` for bit-exact slicing.
- **Automatic Router-Guided Cartridge Paging (`loom.runtime.{pager_index,pager,auto_pager}`):** Collects lazy top-$k$ router probabilities `(inds, scores)` from `LoomCore` with zero per-layer GPU sync, scores every library cartridge by `Base-Glue`-subtracted + IDF-weighted marginal `kept_mass` (with optional 1-hop static `scry` `A_rw_dc`/`A_cf_dc` lookahead), selects chimera stacks via greedy submodular set-cover, and swaps deltas mid-stream via an anti-thrashing EMA LRU bay without resetting KV/SSM cache.
- **Zero-Shard-Load `pread` Store (`loom.runtime.nvme_store` & `loom pack-cart --fast-pread`):** Parses only safetensors JSON headers and reads contiguous expert byte ranges via `os.pread()` on POSIX (or locked `lseek`/`read` fallback on Windows; `BF16`/`U32` bit-exact, `~1,000×` less disk I/O), enabling both `< 1 GB` RAM pure-CPU cartridge packing and per-prompt dynamic expert compilation (`PromptCompiledExpertPager` + `Qwen35LoomRuntime.mount_raw_tensors`).
- **Zero-Full-Download HTTP-Range Streaming (`loom.pack.{remote_http,remote_stream}`):** Inspects safetensors JSON headers and streams only structural OS tensors (`loom remote-extract-core`) or sparse expert byte slices (`loom remote-pack-cart`) directly from Hugging Face HTTPS repos via persistent TLS keep-alive + CDN redirect caching + macro-batched HTTP Range reads (`55–81.6 MB/s`, `<256 MB` RAM).

---

## 5. Local HTTP/SSE Serving APIs (`loom serve` & `loom native serve`)

- **`loom serve` (MoE Co-Processor, `127.0.0.1:8790` default):**
  - `GET /health` · `GET /v1/models`
  - `POST /v1/chat/completions` (`stream: true | false`; optional request `"loom": {"auto_page": bool, "mount": [...]}`; responses include `"loom": {"active_cartridges", "page_events", "decode_tok_s", "ttft_ms"}`)
  - `GET /v1/loom/status` · `GET /v1/loom/cartridges` · `POST /v1/loom/mount` · `POST /v1/loom/autopage`
- **`loom native serve` (4-Organ Native Looped Core, `127.0.0.1:8790` default):**
  - `GET /health` · `GET /v1/models` · `GET /v1/packs`
  - `GET /v1/cartridges` · `POST /v1/cartridges` (catalog-scoped hot-swap: `{"pack": "..."}`, `{"mount": "..."}`, `{"unmount": "...|all"}`, `{"alpha": 0.5}`)
  - `POST /v1/chat/completions` (`stream: true | false`; optional per-request `pack`, `cartridges`, `k_loops`, `cart_alpha`, `pass_mask`; returns `loom_meta` with `routed_cartridges`, `coproc_events`, `tok_s`, `ttft_ms`)
- *(See also `loom driver serve` and `loom ergo serve` for 27B LoopRes and standalone Ergo-1.1T OpenAI endpoints.)*
