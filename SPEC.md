# Loom Package & Runtime Specification (`v1.0`)

All Loom packages are plain directories containing a human-readable `manifest.json` and binary tensor files (`.safetensors` or `.npz`; **pickle is strictly forbidden**). Every binary file is verified by byte size and SHA-256 digest in `manifest.json`.

---

## 1. Three Independently Cacheable Packages

| Package | Directory | Typical Size (Qwen4-35B) | Purpose |
|---|---|---:|---|
| **LoomCore OS** | `LoomCore-*/` | `2.84 GB` (Lite: Q6 OS + Q8 HC + Q4 L00) | 40-layer connected structural OS (`DeltaNet + QSA + 4-HC + shared expert + router gates + embed/lm_head`) + optional `L00` verbatim tape forge (`0.45 GB`). Excludes `17.9 GB` `L01 PLE` and `26.2 GB` dense routed experts. Runs on pure-MLX `loom.runtime.qwen4_backbone` (`strict=True`). |
| **Plato's Key** | `*.loomkey/` | `54–96 MB` (Scaled FP16) | Per-bus ridge linear map (`W_key`, `W_scale`) projecting full-depth host taps `(0%, 28%, 56%, 83%)` onto donor semantic buses `[s0, s1, s2]` at `L_cut`. |
| **Knowledge Cartridge** | `*.loomcart/` | `906 MB` (`k=512` Q4) or `~253 MB` delta | Sparse routed expert weights (`experts.safetensors`, `5.6%` of donor), mandatory `zero_masked` routing policy, strict `discovery_mechanism` enum, disjoint `control_map`, and SHA-256 file digests. |

---

## 2. Strict `discovery_mechanism` Enum (Truth in Naming)

`loom.pack.schema.validate_discovery_mechanism` requires every `.loomcart/manifest.json` to declare a top-level `"discovery_mechanism"` from this closed set:

| Value | Exact Meaning |
|---|---|
| `static_scry_3d_dc` | Zero-prompt, zero-text 3D weight geometry + per-layer DC-cleaned static cross-layer circuit graph (`A_rw_dc` + `A_cf_dc`). Used for zero-prompt `Base-Glue` and vocab-seeded static cartridges. |
| `static_scry_3d` | Zero-prompt, zero-text 3D weight geometry + uncleaned static circuit graph. |
| `static_scry_3d_blind` | Zero-prompt orthogonal-peeled unsupervised spectral + Louvain community discovery on static 3D weights. |
| `manifold_scry_3d` | Unstructured natural raw `.txt` paragraphs run strictly through the `2.84 GB` Standalone `LoomCore` OS (**0 Q&A templates, 0 donor forward passes**) projected onto the cached static `scry` 3D Atlas (`U_in`, `s_in`, `r_unit`) + `A_rw_dc` + `A_cf_dc` graph diffusion. |
| `prompt_rms_baseline` | Explicitly-labeled reference comparator harvested via forward-pass activation RMS on few-shot prompts through the full donor model. |
| `random_ctrl` | Layer-matched strictly disjoint random expert set for built-in causal falsification. |

Legacy or misleading labels (e.g., `"dual_phase_scry"`) are rejected by `loom verify` and `validate_package`.

---

## 3. Wiring & Routing Laws

### 3.1 4-Bus Hybrid Donors (`split_bus`, e.g., Qwen4-35B-A3B)
1. **Host Tap Capture:** Run host layers `0 .. max(tap_layers)` with KV caching, capturing pre-layer residual states at `tap_layers`.
2. **Cross-Tokenizer Alignment & Projection:** Align prompt tokens across unrelated tokenizers via exact character-end boundaries (`loom.pack.bridge.align_prompt_tokens_by_char`) and project through `.loomkey` to obtain `[s0, s1, s2]`.
3. **Verbatim Tape (`L00`):** Run `embed_tokens + L00` on donor token IDs (cached) to forge `s3`.
4. **Connected Back-Half + `zero_masked` Native Gating:** Concatenate `H = [s0, s1, s2, s3]` and run `LoomCore L_cut..L_end`. Every MoE layer computes its untouched router probabilities over all `E` experts and outputs exact `0.0` for unmounted experts (never `-inf` forced rerouting).
5. **Associative Stacking:** Multiple cartridges compose via exact set union `S_A ∪ S_B ∪ ...` with zero weight averaging.

### 3.2 Generalization Laws Across Non-Qwen Donors
- **1-Stream `Embed + Delta` Law (Nemotron-3 Mamba-2 SSM, Qwen3.5-397B):** Fit `.loomkey` to predict `(h_cut - h_L00)` and reconstruct `h_cut = h_L00 + (x_host @ W_delta)`.
- **Post-Norm `kept_mass` Law (Google Gemma-4):** Multiply post-norm sparse MoE output by `kept_mass = sum(w_kept) / sum(w_orig)`.
- **No-Shared-Expert `renorm_if_hit` Law (OpenAI gpt-oss-120b):** When no shared expert exists, renormalize surviving top-k weights only when at least one mounted expert is hit.

---

## 4. Lossless Base-Glue + Delta Packing (`delta_of`)

`loom.pack.delta` factors redundant mid-depth glue across a library into one shared `base_glue.loomcart/` plus per-domain delta cartridges carrying `"cartridge_role": "delta"`, `"delta_of"`, `"delta_base_sha256"`, and `"base_expert_map"`. `loom.runtime.sparse_moe.load_and_merge_cartridges` resolves `delta_of` automatically and slices **only** the exact `base_expert_map` subset for bit-exact parity with standalone cartridges.
