# Loom Compatibility Matrix (Host × Core × Mode × Cartridge)

Loom separates an LLM into three mix-and-match parts — a **Host LLM**, a **`LoomCore` Structural OS**, and hot-swappable **`.loomcart/` Knowledge Cartridges** — connected by a linear **Plato's Key (`.loomkey`)**.

Because different combinations route generation through different output heads and tokenizers, **what works seamlessly depends on 4 deterministic axes**. Run `loom compat` anytime to inspect this matrix in your terminal, or `/carts` inside `loom chat` to see per-cartridge compatibility tags for your active host.

---

## 1. Quick-Pick Guide (Which Combo Should I Run?)

| Goal | Recommended Command | RAM | Speed | What Excels | Known Limit |
|---|---|---:|---:|---|---|
| **Best all-around chat + math/code + multilingual (Swahili/Finnish/CJK) + STEM** | `loom serve --coprocessor --host qwen35_4b` | `7.7–8.9 GB` | `35–48 tok/s` | `100%` math/Python IQ, `38.9% → 72.2%` specialist lift, fluent multilingual paragraphs (shared `248K` vocab), near-zero collateral PPL (`41.85 → 45.10`) | Requires `Qwen3.5-4B` + `qwen35_4b__to__qwen4__L04.loomkey` |
| **Looped recurrent reasoning (`4 loops`) + English factual/STEM/code cartridges** | `loom serve --coprocessor --host dory2_4b` | `10.6 GB` | `11–20 tok/s` | `100%` 4-loop math/code IQ, `2.43×` specialist lift (`7/36 → 17/36` vs `7/36` ctrl) via zero-data static $W_U$ (`97,397` shared tokens, `0` reverse prompts) | **English-centric `131K` host:** foreign-language cartridges inject isolated words/terms (`maji`, `kitabu`, `kirjaston`), **not** fluent multi-sentence foreign paragraphs |
| **Ultra-tiny RAM + 8-cartridge Chimera multilingual scripts (Kanji, Hangul, Greek, Hebrew, Sanskrit, Arabic, Swahili, Finnish)** | `loom console --host olmo2_1b` *(One-Way)* | `4.5–7.3 GB` | `44–68 tok/s` | Core's own `248K` head writes every script fluently (`75%–100%` across 30 domains), works with unrelated `100K/262K/128K` 1B hosts | Pruned MoE core (`94.4%` experts dropped) loses general arithmetic & complex coding (Load-Balancing Wall) |
| **Frontier `397B` research runtime (`5.52 GB` OS + live `os.pread` L2 paging)** | `loom serve --core LoomCore-Qwen3.5-397B --donor-dir ...` | `11–26 GB` | `29–58 tok/s` | `88.9%` mean on pruned specialist probes, zero-key `Qwen3.5-4B + 397B` Tarot (`0/6 → 3/6` in `11.5 GB`) | Spinning HDD I/O limits live L2 paging; pruned 397B alone still hits Load-Balancing Wall on general math |

---

## 2. Full Compatibility Matrix

| Host LLM | Host Vocab | LoomCore | Mode | English Factual / STEM (`tarot`, `pharm`, `rna`, `runes`) | Code / Math (`python`, `rust`, `sql`, `mult`) | Foreign-Language Prose (`swahili`, `finnish`, `arabic`, `kanji`, `hangul`) | Write-Back Mechanism |
|---|---:|---|---|:-:|:-:|---|---|
| **`qwen35_4b`** (`Qwen3.5-4B Q4`) | `248,320` | `qwen4` (`2.84 GB`) | **Co-Processor** | **Full** | **Full** *(100% Host IQ)* | **Full** *(fluent paragraphs)* | Shared-vocab contrastive logit-delta (`z_cart - z_base`) |
| **`dory2_4b`** (`Dory 2.0 4B Q4`, 4 loops) | `131,072` | `qwen4` (`2.84 GB`) | **Co-Processor** | **Full** *(17/36 vs 7/36 ctrl)* | **Full** *(100% 4-loop IQ)* | **Term-only** *(isolated words, not foreign prose)* | Cross-vocab zero-data static $W_U$ `post_norm` residual write-back |
| **`olmo2_1b`** (`OLMo-2-1B Q4`) | `100,278` | `qwen4` (`2.84 GB`) | **One-Way** | **Full** | **Pruned-domain only** | **Full** *(all 248K scripts)* | Forward Plato's Key → Core's `248K` head |
| **`gemma3_1b`** (`Gemma-3-1B BF16`) | `262,144` | `qwen4` (`2.84 GB`) | **One-Way** | **Full** | **Pruned-domain only** | **Full** *(all 248K scripts)* | Forward Plato's Key → Core's `248K` head *(avoid naive Q4)* |
| **`smollm3_3b`** (`SmolLM3-3B Q4`) | `128,256` | `qwen4` (`2.84 GB`) | **One-Way** | **Full** | **Pruned-domain only** | **Full** *(all 248K scripts)* | Forward Plato's Key → Core's `248K` head |
| **`olmo2_1b` / Native** | `100K` / `248K` | `qwen35` (`5.52 GB`) | **One-Way / NVMe** | **Full** *(specialist probes)* | **Limited** *(Load-Balancing Wall)* | **Full** *(all 248K scripts)* | SVD-600 Plato's Key or Native `248K` head |
| **Native `LoomCore`** | `151K` / `129K` | `qwen3_moe` (`SU-01`, `1.64 GB`) / `deepseek_v41` (`12.32 GB`) | **Native (`loom serve --core`)** | **Research / Streaming** | **Limited** *(Load-Balancing Wall)* | **Native donor vocab** | Auto-dispatched `LiveNativeCoreBackend` (`strict=True`) |

---

## 3. The 4 Structural Rules Behind Compatibility

1. **Cartridges are donor-architecture bound (Hard Rule):**  
   A `.loomcart/` stores exact sparse expert weights from one donor MoE (`manifest.json` records `donor.id` and `cut_layer`). Qwen4 `L04` cartridges only mount on `LoomCore-v1.1-qwen4-lite`; `Qwen3.5-397B` cartridges only mount on `LoomCore-Qwen3.5-397B`.
2. **One-Way Mode vs. Round-Trip Co-Processor Mode:**  
   - In **One-Way Mode**, the tiny `1B` host drives layers `0..3` through a Forward Plato's Key, and **`LoomCore`'s own `248K` head writes every output token**. That's why `OLMo-2-1B` (100K English-heavy vocab) can fluently stream Kanji, Hangul, Greek, Hebrew, Sanskrit, Swahili, and Finnish — at the cost of pruned general reasoning.
   - In **Round-Trip Co-Processor Mode (`--coprocessor`)**, the **intact Host writes every output token** (preserving `100%` of its math, code, and reasoning), while `LoomCore` injects counterfactual specialist deltas `(cart - base)` back into the Host.
3. **Tokenizer Overlap & Host Language Fluency Determine Co-Processor Range:**  
   - **Shared Vocabulary (`qwen35_4b` ↔ `qwen4`, `248K/248K`):** Exact contrastive logit deltas cover every token in the vocabulary, so the host can compose fluent multilingual paragraphs (`"tell me about tarot in Swahili"`).
   - **Cross-Tokenizer (`dory2_4b` `131K` ↔ `qwen4` `248K`):** Our zero-data static $W_U$ Reverse Plato's Key aligns all `97,397` exact shared token strings with zero prompts. Because `Dory 2.0 4B` is English-centric (`0/6` Swahili alone) and shares primarily English/scientific/code tokens with Qwen4, static $W_U$ write-back cleanly injects **English facts, scientific terms, runes, tarot cards, and isolated foreign words** — while multi-sentence foreign prose requires a host that natively speaks that language (`qwen35_4b`) or One-Way mode (`olmo2_1b`).
4. **Why Pretrained Looped Hosts Use `post_norm` Write-Back:**  
   Probing `Dory 2.0 4B` across all 52 layers showed its 4-loop working memory lives in an orthogonal latent subspace ($\cos \le 0.10$ to output space), and mid-stack `L44–L50` injections get partially pulled back toward pretrained priors by downstream output MLPs (`12/36` at `L48` vs `17/36` at `post_norm`, `+0.0 pp` ctrl). Pretrained looped hosts therefore write back at `post_norm`; direct inside-loop cartridge injection requires a native cartridge-ported looped chassis.

---

## 4. Check Compatibility From the CLI

```bash
# Show the full Host × Core × Mode matrix
loom compat

# Check a specific Host + Cartridge combo
loom compat --host dory2_4b --domain swahili_vocab --mode coprocessor
loom compat --host qwen35_4b --domain swahili_vocab --mode coprocessor
```
