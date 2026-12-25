# Loom Package & Runtime Specification (`v1.1`)

All Loom packages are plain directories containing a human-readable `manifest.json` and binary tensor files (`.safetensors` or `.npz`; **pickle is strictly forbidden**). Every binary file is verified by byte size and SHA-256 digest in `manifest.json`.

## 1. Three Independently Cacheable Packages

| Package | Directory | Typical Size | Shared Across | Contents |
|---|---|---:|---|---|
| **LoomCore** | `LoomCore-v1.1-qwen4-lite/` | `2.84 GB` | All hosts & cartridges | 40L structural OS (`2.39 GB`: Q6 attn/embed/shared + Q8 4-stream HC) + Q4 `L00` verbatim tape forge (`0.45 GB`). Excludes `17.9 GB` `L01 PLE` and `26.2 GB` dense routed experts. Runs on a self-contained pure-MLX backbone (`loom.qwen4_backbone`). |
| **Host Adapter** | `*.loomkey/` | `54–96 MB` | All cartridges for `(host, donor, cut)` | Scaled FP16 linear ridge bridge (`W_key`, `W_scale`) mapping host full-depth semantic taps `(0%, 28%, 56%, 83%)` to donor semantic buses at `L_cut`. |
| **Skill Cartridge** | `*.loomcart/` | `906 MB` (`k=512` Q4) or `~253 MB` delta | Hot-swappable & associatively stackable | Sparse `scry`-selected routed expert weights (`experts.safetensors`, `5.6%` of donor), mandatory `zero_masked` routing spec, disjoint `control_map`, optional `silence_gate.npz`, and `leakage_audit`. |

## 2. Wiring & Routing Laws Across Donor Architectures

### 2.1 4-Bus Hybrid Donors (`split_bus`, e.g., Qwen4-35B-A3B)
1. **Host Tap Capture:** Run host layers `0 .. max(tap_layers)` (skipping final host layers and host `lm_head`) with standard KV caching, capturing pre-layer residual states at `tap_layers`.
2. **Semantic Projection:** Align prompt tokens across unrelated tokenizers via exact character-end boundaries (`loom.align.align_prompt_tokens_by_char`) and project through `.loomkey` to obtain `[s0, s1, s2]`.
3. **Verbatim Tape (`L00`):** Run `embed_tokens + L00` on donor token IDs (with recurrent cache `cache[0]`) to forge `s3`.
4. **Connected Back-Half:** Concatenate `H = [s0, s1, s2, s3]` and execute `LoomCore L04..L39` with mounted sparse experts under **`zero_masked` native gating** (untouched 256-expert router probabilities; exact `0.0` for unmounted experts).
5. **Incremental Multi-Token Decode:** Feed each emitted donor token into `L00` (O(1) cached) and advance the host KV cache by the minimal token delta (with automatic `trim_prompt_cache` rewind on rare BPE boundary re-merges).

### 2.2 Generalization Laws for Non-Qwen MoE Donors
- **1-Stream `Embed + Host Delta` Law (e.g., NVIDIA Nemotron-3 Mamba-2 SSM):** On 1-stream MoEs without explicit multi-bus hyper-connections, fit `.loomkey` to predict the semantic delta `(h_cut − h_L00)` and reconstruct `h_cut = h_L00 + (xh @ W_delta)`.
- **Post-Norm `Zero-Masked` Scaling Law (e.g., Google Gemma-4):** When an MoE applies `RMSNorm` after routed experts (`post_feedforward_layernorm_2`), multiply the post-norm output by `kept_mass = sum(w_kept) / sum(w_orig)` so RMSNorm does not re-amplify sparse outputs by `~20×`.

## 3. Lossless Base-Glue & Delta Cartridges (`schema_version: "0.2"`)

Because ~67.5% of expert slots are shared mid-depth glue across large cartridge libraries, `loom.delta` supports lossless factoring:
- **`cartridge_role: "base_glue"`:** Stores shared experts occurring in `>= min_freq` cartridges once in `base_glue.loomcart/experts.safetensors`.
- **`cartridge_role: "delta"`:** Stores only domain-unique experts in `experts.safetensors`, plus `"delta_of": "<base_glue_dir>"`, `"delta_base_sha256"`, and `"base_expert_map"` (the exact subset of `base_glue` experts belonging to this domain).
- **Exact Bit-for-Bit Resolution:** `loom.sparse_moe.load_and_merge_cartridges` resolves `delta_of` automatically and slices **only** the union of requested `base_expert_map` entries from `base_glue`, guaranteeing exact weight and expert-count identity with standalone cartridges and zero extra GPU RAM bloat.

## 4. Non-Negotiable Verification Rules

- **Zero Probe/Eval Overlap:** `leakage_audit.probe_eval_overlap == 0` enforced by `loom.schema.validate_package`.
- **Disjoint Random Control:** Every domain `.loomcart/` carries an exact layer-matched disjoint `control_map` (`.ctrl` companion package) for live falsification.
- **Associative Composition:** Multiple `.loomcart/` packages stack by exact set union of `(layer, expert_id)` with zero weight averaging.
