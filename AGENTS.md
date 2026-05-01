# AGENTS.md

Guidance for AI coding agents (Claude Code, Cursor, Aider, etc.) working in
this repository.

## Project shape

This is a **single-file, zero-dependency Python tool** (`pe_scan.py`) that
extracts positional-encoding metadata from locally installed LLMs. It is
intentionally small. Resist the urge to refactor it into a package, add a
CLI framework, introduce config files, or split it into modules until there
is a concrete reason to.

Target Python: **3.9+**. Standard library only.

## Hard rules

1. **No third-party dependencies.** Do not add `gguf`, `transformers`,
   `torch`, `huggingface_hub`, `pydantic`, `click`, `rich`, etc. The whole
   point is that this script runs anywhere with a stock Python install.
   The GGUF header parser in `parse_gguf_metadata` exists precisely so we
   don't take a `gguf` dep — keep it.
2. **No network calls.** Everything operates on files already on disk.
3. **No tensor loading.** Read GGUF *headers* only. We never need weights.
4. **Don't break the JSON / Markdown schema** unless explicitly asked. Other
   tools (luxe configs, downstream scripts) may consume `--format json`.

## File layout

```
pe_scan.py        # the entire tool
README.md         # user-facing docs
AGENTS.md         # this file
```

Sections inside `pe_scan.py`, in order:

1. GGUF header parser (`_read_gguf_value`, `parse_gguf_metadata`)
2. `PEInfo` dataclass — the canonical record shape
3. `_pe_from_gguf`, `_pe_from_hf_config` — extractors
4. `ntk_theta`, `build_suggestions` — math
5. Source scanners (`scan_ollama`, `scan_gguf_dir`, `scan_hf_cache`,
   `scan_lmstudio`)
6. Formatters (`fmt_console`, `fmt_markdown`, `fmt_json`)
7. `main` + arg parsing

When adding a feature, find the section above and put it there. Don't
introduce new top-level abstractions.

## Common tasks

### Adding support for a new architecture

If a new arch (e.g. `gemma4`, `llama4`) is showing up as `unknown`:

- For **HF/MLX configs**: add the `model_type` string to `rope_archs` in
  `_pe_from_hf_config`. That handles the case where `rope_theta` is omitted
  but the model uses RoPE with the default 10,000.
- For **GGUF**: the metadata keys are arch-prefixed
  (`<arch>.rope.freq_base`, etc.). If a new arch uses non-standard keys,
  add a fallback lookup in `_pe_from_gguf` keyed off `general.architecture`.

When in doubt, check the model's `config.json` on Hugging Face to confirm
the actual θ and trained context before hard-coding anything.

### MLX/quantized configs that strip fields

MLX-community repos and some quantized GGUFs drop fields that match the
`transformers` class defaults (`rope_theta`, `max_position_embeddings`,
`rope_local_base_freq`, `sliding_window`). The runtime fills them in from
the model's `*Config` class.

We mirror that behavior via `HF_ARCH_DEFAULTS` in `pe_scan.py`. When you add
a new arch and notice it's missing θ or context in the report, add the
defaults from the upstream transformers `*Config` *class definition* (not a
specific checkpoint). Only add fields that are genuinely defaulted by the
class — never invent values.

### Multimodal / composite configs

Gemma 3, Llama 4, and similar models nest LM fields under `text_config` in
their `config.json`. `_pe_from_hf_config` promotes that subtree onto the
top level before parsing, preserving the outer `model_type` as the
architecture name. If you encounter a new layout (e.g. `language_config`,
`llm_config`), add it to that promotion step rather than threading nested
lookups through the function.

### Dual-theta architectures

Gemma 3 and similar split-attention designs use two RoPE bases — a global
θ (`rope_theta`) for full-attention layers and a local θ
(`rope_local_base_freq`) for sliding-window layers. Both are surfaced via
the `local_theta` and `sliding_window` fields on `PEInfo`. NTK suggestions
are computed against the *global* θ only; if a future task needs local-θ
extension math, add it as a new helper next to `ntk_theta` and a parallel
suggestion block — don't overload the existing one.

### YaRN / LongRoPE extras

YaRN exposes `attn_factor`, `beta_fast`, `beta_slow`, `mscale`,
`mscale_all_dim`, and `extrapolation_factor` under `rope_scaling`. Those
land in `PEInfo.yarn_params` when present. LongRoPE's `short_factor` and
`long_factor` are summarized (length, min, max) in
`PEInfo.longrope_params` rather than copied verbatim — the full arrays are
large and noisy. If a downstream consumer needs them in full, expose a
flag rather than always emitting them.

### `rope_parameters` (transformers ≥ 4.57)

Newer configs (e.g. Qwen 3.5 MoE) replace the separate top-level
`rope_theta` and `rope_scaling` fields with a single `rope_parameters`
block that holds both. `_pe_from_hf_config` reads it as a fallback when
the legacy keys are absent: `rope_theta` is hoisted to the top level and
the rest of the dict is used as the canonical `rope_scaling`. Don't
duplicate the parsing — extend the existing rope_scaling branch instead.

### M-RoPE (multimodal rotary)

Qwen 2-VL, Qwen 3.5, and similar VL-capable models use M-RoPE, which
splits the rotation budget across temporal/height/width axes via
`mrope_section` (e.g. `[11, 11, 10]`) and may set `mrope_interleaved`.
These land on `PEInfo.mrope_params`. We surface them informationally; the
NTK suggestion math doesn't account for the multi-axis split.

### Adding a new source path

Add the default path to the `DEFAULT_PATHS` dict and a corresponding scanner
call in `main`. If the source uses an existing format (GGUF or HF/MLX), reuse
`scan_gguf_dir` / `scan_hf_cache` instead of writing a new scanner.

### Changing the suggestions math

`ntk_theta` implements the NTK-aware (no-finetune) formula:

```
new_θ = θ × s^(d / (d - 2))      where s = target_ctx / trained_ctx
```

If you add YaRN θ-band math or LongRoPE-style per-frequency scaling, put it
in a new helper next to `ntk_theta`, *not* inside the formatter. Keep the
math pure and testable.

The "trained ctx" used as the NTK base is `original_context or base_context`
— this is the pre-scaled value when `rope_scaling` is active. Do not
regress this; it caused a real bug during initial development (a YaRN×40
DeepSeek model was reporting `active_ctx = 6.5M` instead of `163,840`).

## Verification

Run against the developer's local model installs:

```bash
python3 pe_scan.py
```

Sanity checks the output should always pass:

- Every `RoPE` model has a non-null `theta` and `trained ctx`.
- For models with `is_active_scaling`, `active_ctx > trained_ctx`.
- NTK 2× θ should be roughly `θ × 2^(d/(d-2))` ≈ `θ × 2.03` for `d=128`.
- A known reference: Llama-3-8B → θ=500,000, trained ctx=8,192, d=128.
- A known dual-theta reference: Gemma 3 27B → global θ=1,000,000, local
  θ=10,000, sliding window=1,024.
- Qwen 2.5 sets `sliding_window: 131072` but `use_sliding_window: false` —
  the scanner must *not* show a sliding window for these models.

When changing extractors, diff the JSON output (`--format json`) before and
after to make sure no fields silently dropped.

## Style

- Match existing style: dataclasses, `Optional[T]`, `Path` not `os.path`.
- Comments only where the *why* is non-obvious. Don't narrate what the code
  does. The HF-config quirk about `max_position_embeddings` being post-scaled
  is exactly the kind of thing that warrants a comment.
- No emojis in source files.
- Keep functions short. If a scanner grows past ~40 lines, it's probably
  doing too much — split out the per-file extraction.

## Things to ask before doing

- Adding any dependency.
- Changing the public CLI flags or output schema.
- Splitting `pe_scan.py` into multiple files.
- Adding tests (the project has none yet — discuss framework first).
