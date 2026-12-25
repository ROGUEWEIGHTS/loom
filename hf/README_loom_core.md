---
license: apache-2.0
library_name: mlx
tags:
  - loom
  - rogueweights
  - mlx
  - apple-silicon
  - moe
  - modular-ai
  - knowledge-cartridges
---

# LoomCore v1.1 Lite (`RogueWeights/loom-core-qwen4-lite`)

Standalone **`2.84 GB`** 4-Bus Structural Intelligence OS extracted from the open-weight `Qwen4-35B-A3B` MoE donor — **zero `17.9 GB` `L01 PLE` table, zero `26.2 GB` dense routed experts, zero distillation**.

Runs on Loom's **self-contained pure-MLX backbone** (no `omlx` or `mlx-vlm` required). Pair `LoomCore` with any small dense host model (`OLMo-2-1B`, `Gemma-3-1B`, `SmolLM3-3B`), a `54–96 MB` `.loomkey` adapter, and one or more `906 MB` Q4 `.loomcart` skill cartridges to inject new languages and skills in `~145 ms` at `4.5–7.3 GB` total live RAM and `44–68 tok/s`.

## Contents

- `loomcore.safetensors` (`2.39 GB`): 40-layer connected structural OS (`Q6` DeltaNet/QSA/embed/lm_head/shared_expert + `Q8` 4-stream hyper-connections + `BF16` routers/norms).
- `l00_forge_experts.safetensors` (`0.45 GB`): Q4 Layer-0 verbatim tape forge (`s3`, load-bearing for numeric/digit precision).
- `config.json`, `manifest.json` (SHA-256 verified), and Qwen4 tokenizer files.

## Quickstart

```bash
pip install "rogueweights-loom[mlx] @ git+https://github.com/rogueweights/loom.git"
loom pull --bundle chimera
loom console --demo
```

## Links & Attribution

- **Code & CLI:** [github.com/rogueweights/loom](https://github.com/rogueweights/loom)
- **Host Adapters (`.loomkey`):** [RogueWeights/loom-keys-qwen4](https://huggingface.co/RogueWeights/loom-keys-qwen4)
- **Skill Cartridges (`.loomcart`):** [RogueWeights/loom-cartridges-qwen4-q4](https://huggingface.co/RogueWeights/loom-cartridges-qwen4-q4)
- **Showcase:** [rogueweights.com](https://rogueweights.com)
- **Upstream Donor:** Extracted from `Qwen4-35B-A3B` (Qwen Team, Alibaba Cloud, Apache-2.0).
