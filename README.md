# lpe-rope-calc

A zero-dependency Python tool that scans locally installed LLMs (Ollama, LM
Studio, llama.cpp, MLX/Hugging Face caches) and reports their **positional
encoding** parameters — RoPE θ, trained context, active context, and active
scaling (linear / YaRN / dynamic / longrope) — then computes **NTK-aware θ
values** for 2× / 4× / 8× context extension.

Built to feed [luxe](#) NTK-aware and YaRN scaling configs with empirically
correct base values rather than guessed ones.

## Quick start

```bash
python3 pe_scan.py                                  # console report
python3 pe_scan.py --save report.md   --format md   # markdown table
python3 pe_scan.py --save report.json --format json # raw JSON
python3 pe_scan.py --path ~/dev/my-ggufs            # extra scan path (repeatable)
python3 pe_scan.py --no-default-paths --path /mnt/models
```

Requires Python 3.9+. No third-party packages.

## What it scans

| Source         | Default path(s)                                                |
| -------------- | -------------------------------------------------------------- |
| Ollama         | `~/.ollama/models`                                             |
| LM Studio      | `~/.lmstudio/models`, `~/.cache/lm-studio/models`              |
| MLX / HF / llama.cpp | `~/.cache/huggingface/hub`                               |
| Custom         | any directory passed via `--path` (recursively, GGUF + HF)     |

GGUF files are read via a built-in header parser (no `gguf` package required).
HF / MLX directories are detected by the presence of `config.json` plus a
weights file (`*.safetensors`, `*.bin`, `*.npz`, `*.gguf`).

## What it reports

For each model:

- **PE type** — `RoPE`, `LPE` (learned, e.g. GPT-2 / BERT), or `unknown`
- **Architecture** — `llama`, `qwen2`, `deepseek_v2`, ...
- **Base θ** — RoPE frequency base (`rope_theta` / `rope.freq_base`)
- **Trained ctx** — pre-scaling context the model was trained with
- **Active ctx** — currently configured maximum (post-scaling if applicable)
- **Scaling** — `base` if no scaling, otherwise `<type>×<factor>` (e.g. `yarn×40.0`)
- **NTK-aware extension table** — suggested θ for 2× / 4× / 8× targets:

  ```
  new_θ = θ × (target_ctx / trained_ctx)^(d / (d - 2))
  ```

  where `d` is the RoPE dimension count.

### Reading the suggestions

- **2×** is generally usable without fine-tuning (NTK-aware).
- **4×** typically requires YaRN to maintain quality.
- **8×** usually requires fine-tuning or aggressive YaRN.

The trained-ctx column is what you should treat as the model's effective base
— *not* the post-scaled `max_position_embeddings` you'll see in many configs.

## Example

```
=== HF (5 models) ===

  mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit  [RoPE, deepseek_v2]
    theta:        10,000
    trained ctx:  4,096    active ctx:   163,840    scaling: yarn×40.0
    rope dim: 128
    NTK-aware extension (no finetune required for 2x):
      2x → ctx 8,192     theta 20,221.26
      4x → ctx 16,384    theta 40,889.94
      8x → ctx 32,768    theta 82,684.62
    note: Recommended ctx without finetune: ≤8192 via NTK (theta 20221.26).
          4x usable with YaRN.
```

## Output formats

- `console` (default) — grouped by source, human-readable.
- `md` — single Markdown table; good for committing alongside config changes.
- `json` — array of records, one per model, with full `PEInfo` fields.

## Caveats

- Newer GGUF architectures (`gemma4`, `llama4`, `qwen3_5_moe`, etc.) may not
  expose RoPE keys under their own arch prefix yet. Those entries appear as
  `unknown`. Add the arch to `rope_archs` in `pe_scan.py` or add a per-arch
  fallback in `_pe_from_gguf`.
- Non-LLM entries in the HF cache (TTS, vision-only) will show as `unknown`
  with no θ — expected.
- LongRoPE configurations (Phi-3.5+) are detected as scaling but the per-band
  θ adjustments aren't computed; only the scalar factor is shown.

## License

Private project. Do not redistribute.
