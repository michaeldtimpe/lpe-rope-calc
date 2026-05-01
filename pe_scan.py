#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 Michael Timpe
"""
pe_scan.py — Scan local model installs for positional-encoding metadata.

Detects RoPE vs learned PE, extracts global/local theta, base context,
sliding window, scaling type and YaRN/LongRoPE params, and suggests NTK-aware
theta values for context extension. Sources scanned by default:

  - Ollama:     ~/.ollama/models
  - LM Studio:  ~/.lmstudio/models, ~/.cache/lm-studio/models
  - llama.cpp / MLX / HF: ~/.cache/huggingface/hub
  - Extra:      --path <dir> (repeatable)

For multimodal configs (Gemma 3, Llama 4, etc.) text_config is promoted onto
the top level. For arches whose MLX/quantized configs strip rope_theta /
max_position_embeddings / rope_local_base_freq / sliding_window, fallback
defaults from the upstream transformers *Config classes are applied (see
HF_ARCH_DEFAULTS).

No third-party dependencies.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional

# ---------------------------------------------------------------------------
# GGUF metadata reader (header only — does not load tensors)
# ---------------------------------------------------------------------------

GGUF_MAGIC = b"GGUF"


def _read_gguf_value(f, vtype: int) -> Any:
    if vtype == 0:  return struct.unpack("<B", f.read(1))[0]
    if vtype == 1:  return struct.unpack("<b", f.read(1))[0]
    if vtype == 2:  return struct.unpack("<H", f.read(2))[0]
    if vtype == 3:  return struct.unpack("<h", f.read(2))[0]
    if vtype == 4:  return struct.unpack("<I", f.read(4))[0]
    if vtype == 5:  return struct.unpack("<i", f.read(4))[0]
    if vtype == 6:  return struct.unpack("<f", f.read(4))[0]
    if vtype == 7:  return struct.unpack("<?", f.read(1))[0]
    if vtype == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")
    if vtype == 9:
        atype = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        return [_read_gguf_value(f, atype) for _ in range(n)]
    if vtype == 10: return struct.unpack("<Q", f.read(8))[0]
    if vtype == 11: return struct.unpack("<q", f.read(8))[0]
    if vtype == 12: return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"unknown gguf type {vtype}")


def parse_gguf_metadata(path: Path) -> Optional[dict]:
    try:
        with open(path, "rb") as f:
            if f.read(4) != GGUF_MAGIC:
                return None
            version = struct.unpack("<I", f.read(4))[0]
            if version < 2:
                return None
            _tensor_count = struct.unpack("<Q", f.read(8))[0]
            kv_count = struct.unpack("<Q", f.read(8))[0]
            meta: dict[str, Any] = {}
            for _ in range(kv_count):
                klen = struct.unpack("<Q", f.read(8))[0]
                key = f.read(klen).decode("utf-8", errors="replace")
                vtype = struct.unpack("<I", f.read(4))[0]
                try:
                    val = _read_gguf_value(f, vtype)
                except Exception:
                    return meta
                # tokenizer arrays are huge — store a stub
                if isinstance(val, list) and len(val) > 16:
                    meta[key] = f"<array len={len(val)}>"
                else:
                    meta[key] = val
            return meta
    except (OSError, struct.error):
        return None


# ---------------------------------------------------------------------------
# Positional-encoding extraction
# ---------------------------------------------------------------------------


@dataclass
class PEInfo:
    source: str                          # ollama / lmstudio / hf / mlx / path
    name: str
    path: str
    format: str                          # gguf / safetensors / unknown
    architecture: str = ""
    pe_type: str = "unknown"             # RoPE / LPE / NoPE / unknown
    base_theta: Optional[float] = None
    base_context: Optional[int] = None
    rope_dim: Optional[int] = None
    head_dim: Optional[int] = None
    # Some architectures (Gemma3, Llama 4, etc.) interleave global-attention
    # layers with sliding-window/local-attention layers that use a *different*
    # RoPE base. local_theta + sliding_window describe that local branch.
    local_theta: Optional[float] = None
    sliding_window: Optional[int] = None
    scaling_type: Optional[str] = None   # linear / yarn / dynamic / longrope / None
    scaling_factor: Optional[float] = None
    original_context: Optional[int] = None
    active_context: Optional[int] = None # = base_context * factor (if scaled)
    is_active_scaling: bool = False
    # YaRN (attn_factor / beta_fast / beta_slow / mscale*) and LongRoPE
    # (short_factor / long_factor summaries) extras, when the scaling type
    # exposes them. Empty dict otherwise.
    yarn_params: dict = field(default_factory=dict)
    longrope_params: dict = field(default_factory=dict)
    # M-RoPE (multimodal rotary, e.g. Qwen3.5 / Qwen2-VL) keys: mrope_section
    # (per-axis rotation budget) and mrope_interleaved.
    mrope_params: dict = field(default_factory=dict)
    suggestions: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _pe_from_gguf(meta: dict) -> dict:
    """Pull RoPE/LPE fields out of a GGUF metadata dict."""
    arch = meta.get("general.architecture", "")
    out: dict[str, Any] = {"architecture": arch}

    base_ctx = meta.get(f"{arch}.context_length")
    theta = meta.get(f"{arch}.rope.freq_base")
    rope_dim = meta.get(f"{arch}.rope.dimension_count")
    head_dim = (
        meta.get(f"{arch}.attention.head_count")
        and meta.get(f"{arch}.embedding_length")
        and meta[f"{arch}.embedding_length"] // meta[f"{arch}.attention.head_count"]
    )

    s_type = meta.get(f"{arch}.rope.scaling.type")
    s_factor = meta.get(f"{arch}.rope.scaling.factor")
    s_orig = meta.get(f"{arch}.rope.scaling.original_context_length")

    # Dual-theta (Gemma3, etc.) and sliding window. llama.cpp's converter emits
    # these under arch-prefixed keys when present; absent on older arches.
    local_theta = meta.get(f"{arch}.rope.freq_base_local")
    sliding_window = (
        meta.get(f"{arch}.attention.sliding_window")
        or meta.get(f"{arch}.attention.local_attention_window")
    )

    if theta is not None:
        out["pe_type"] = "RoPE"
    elif arch in {"gpt2", "bert"}:
        out["pe_type"] = "LPE"
    else:
        out["pe_type"] = "unknown"

    out["base_theta"] = float(theta) if theta is not None else None
    out["base_context"] = int(base_ctx) if base_ctx is not None else None
    out["rope_dim"] = int(rope_dim) if rope_dim is not None else None
    if head_dim:
        out["head_dim"] = int(head_dim)
    if local_theta is not None:
        out["local_theta"] = float(local_theta)
    if sliding_window is not None:
        out["sliding_window"] = int(sliding_window)

    if s_type and s_type != "none":
        out["scaling_type"] = str(s_type)
        out["is_active_scaling"] = True
    if s_factor:
        out["scaling_factor"] = float(s_factor)
    if s_orig:
        out["original_context"] = int(s_orig)

    if str(s_type).lower() == "yarn":
        yarn = {}
        for k in ("attn_factor", "beta_fast", "beta_slow"):
            v = meta.get(f"{arch}.rope.scaling.{k}")
            if v is not None:
                yarn[k] = v
        if yarn:
            out["yarn_params"] = yarn
    return out


# Defaults for architectures where MLX/quantized configs commonly strip
# rope_theta / max_position_embeddings and rely on transformers class defaults.
# Values mirror the upstream transformers *Config classes. rope_local_base_freq
# and sliding_window apply to architectures with split global/local attention.
HF_ARCH_DEFAULTS: dict[str, dict[str, Any]] = {
    "gemma3":      {"rope_theta": 1_000_000.0, "max_position_embeddings": 131_072,
                    "rope_local_base_freq": 10_000.0, "sliding_window": 1_024},
    "gemma3_text": {"rope_theta": 1_000_000.0, "max_position_embeddings": 131_072,
                    "rope_local_base_freq": 10_000.0, "sliding_window": 1_024},
    "gemma2":      {"rope_theta": 10_000.0,    "max_position_embeddings": 8_192,
                    "sliding_window": 4_096},
    "gemma":       {"rope_theta": 10_000.0,    "max_position_embeddings": 8_192},
}


def _pe_from_hf_config(cfg_path: Path) -> dict:
    with open(cfg_path) as f:
        cfg = json.load(f)

    # Multimodal/composite configs (Gemma3, Llama 4, etc.) nest the LM fields
    # under text_config. Promote those onto the top level so the rest of the
    # parser works uniformly. Preserve the outer model_type as the architecture.
    if isinstance(cfg.get("text_config"), dict):
        outer_model_type = cfg.get("model_type")
        cfg = {**cfg, **cfg["text_config"]}
        if outer_model_type:
            cfg["model_type"] = outer_model_type

    out: dict[str, Any] = {"architecture": cfg.get("model_type", "")}

    # transformers >=4.57 stores RoPE config under `rope_parameters` (a single
    # block holding rope_theta + scaling/mrope details) instead of separate
    # top-level rope_theta / rope_scaling fields. Treat it as the canonical
    # source when present, falling back to the legacy keys.
    rope_parameters = cfg.get("rope_parameters")
    if isinstance(rope_parameters, dict):
        if cfg.get("rope_theta") is None and "rope_theta" in rope_parameters:
            cfg["rope_theta"] = rope_parameters["rope_theta"]
        # rope_parameters subsumes rope_scaling. Only synthesize a scaling
        # dict from it if no explicit rope_scaling was provided.
        if cfg.get("rope_scaling") is None:
            cfg["rope_scaling"] = rope_parameters

    defaults = HF_ARCH_DEFAULTS.get(out["architecture"], {})
    theta = cfg.get("rope_theta", defaults.get("rope_theta"))
    base_ctx = cfg.get("max_position_embeddings", defaults.get("max_position_embeddings"))
    rope_scaling = cfg.get("rope_scaling")
    pos_emb_type = str(cfg.get("position_embedding_type", "")).lower()

    n_heads = cfg.get("num_attention_heads")
    hidden = cfg.get("hidden_size")
    head_dim = cfg.get("head_dim") or (hidden // n_heads if hidden and n_heads else None)
    partial = cfg.get("partial_rotary_factor", 1.0)
    rope_dim = int(head_dim * partial) if head_dim else None

    if theta is not None or "rotary" in pos_emb_type or "rope" in pos_emb_type:
        out["pe_type"] = "RoPE"
    elif pos_emb_type in {"absolute", "learned"} or out["architecture"] in {"gpt2", "bert"}:
        out["pe_type"] = "LPE"
    elif theta is None and pos_emb_type == "":
        # Many modern HF configs omit position_embedding_type but use RoPE
        # if the model_type is in this list, treat as RoPE w/ default theta=10000
        rope_archs = {
            "llama", "llama4", "mistral", "mixtral",
            "qwen", "qwen2", "qwen2_moe", "qwen3", "qwen3_moe", "qwen3_5_moe",
            "gemma", "gemma2", "gemma3", "gemma4",
            "phi", "phi3", "phi4",
            "deepseek_v2", "deepseek_v3",
            "cohere", "command_r", "starcoder2", "olmo", "olmo2",
            "internlm2", "yi", "baichuan", "stablelm",
        }
        out["pe_type"] = "RoPE" if out["architecture"] in rope_archs else "unknown"
    else:
        out["pe_type"] = "unknown"

    out["base_theta"] = float(theta) if theta is not None else None
    out["base_context"] = int(base_ctx) if base_ctx is not None else None
    out["head_dim"] = int(head_dim) if head_dim else None
    out["rope_dim"] = rope_dim

    local_theta = cfg.get("rope_local_base_freq", defaults.get("rope_local_base_freq"))
    # Some configs (Qwen2.5) declare sliding_window but disable it via
    # use_sliding_window=False. Treat that as "no sliding window."
    sw_enabled = cfg.get("use_sliding_window", True)
    sliding_window = cfg.get("sliding_window", defaults.get("sliding_window"))
    if local_theta is not None:
        out["local_theta"] = float(local_theta)
    if sliding_window is not None and sw_enabled:
        out["sliding_window"] = int(sliding_window)

    if isinstance(rope_scaling, dict):
        rs_type = rope_scaling.get("type") or rope_scaling.get("rope_type")
        rs_factor = rope_scaling.get("factor")
        rs_orig = rope_scaling.get("original_max_position_embeddings")
        if rs_type and rs_type != "default":
            out["scaling_type"] = str(rs_type)
            out["is_active_scaling"] = True
        if rs_factor:
            out["scaling_factor"] = float(rs_factor)
        if rs_orig:
            out["original_context"] = int(rs_orig)

        mrope_section = rope_scaling.get("mrope_section")
        if isinstance(mrope_section, list) and mrope_section:
            mrope = {"section": [int(x) for x in mrope_section]}
            if "mrope_interleaved" in rope_scaling:
                mrope["interleaved"] = bool(rope_scaling["mrope_interleaved"])
            out["mrope_params"] = mrope

        if str(rs_type).lower() == "yarn":
            yarn = {}
            for k in ("attn_factor", "beta_fast", "beta_slow",
                      "mscale", "mscale_all_dim", "extrapolation_factor"):
                if k in rope_scaling and rope_scaling[k] is not None:
                    yarn[k] = rope_scaling[k]
            if yarn:
                out["yarn_params"] = yarn
        elif str(rs_type).lower() == "longrope":
            lr = {}
            sf = rope_scaling.get("short_factor")
            lf = rope_scaling.get("long_factor")
            if isinstance(sf, list) and sf:
                lr["short_factor"] = {"len": len(sf), "min": float(min(sf)),
                                      "max": float(max(sf))}
            if isinstance(lf, list) and lf:
                lr["long_factor"] = {"len": len(lf), "min": float(min(lf)),
                                     "max": float(max(lf))}
            if lr:
                out["longrope_params"] = lr
    return out


# ---------------------------------------------------------------------------
# NTK-aware / YaRN suggestions
# ---------------------------------------------------------------------------


def ntk_theta(base_theta: float, base_ctx: int, target_ctx: int, rope_dim: int) -> float:
    """NTK-aware (no fine-tuning) theta scaling.  new_theta = theta * s^(d/(d-2))"""
    if rope_dim is None or rope_dim < 4 or base_ctx <= 0:
        return base_theta
    scale = target_ctx / base_ctx
    if scale <= 1.0:
        return base_theta
    return base_theta * (scale ** (rope_dim / (rope_dim - 2)))


def build_suggestions(info: PEInfo) -> None:
    if info.pe_type != "RoPE" or not info.base_theta or not info.base_context:
        return

    # In HF/GGUF convention, base_context (max_position_embeddings / context_length)
    # is the *post-scaled* limit when rope_scaling is set; original_context is the
    # pre-trained limit. Active = post-scaled, base-for-NTK = pre-scaled.
    base_ctx = info.original_context or info.base_context
    info.active_context = info.base_context

    rope_dim = info.rope_dim or info.head_dim
    if not rope_dim:
        info.notes.append("rope_dim unknown — NTK theta not computed")
        return

    sugg = {}
    for label, mult in [("2x", 2), ("4x", 4), ("8x", 8)]:
        target = base_ctx * mult
        new_theta = ntk_theta(info.base_theta, base_ctx, target, rope_dim)
        sugg[label] = {
            "target_ctx": target,
            "ntk_theta": round(new_theta, 2),
            "linear_factor": mult,
        }
    info.suggestions = sugg

    # Recommendation: 2x is generally safe without finetune, 4x degrades, 8x heavy
    info.notes.append(
        f"Recommended ctx without finetune: ≤{base_ctx * 2} via NTK "
        f"(theta {sugg['2x']['ntk_theta']}). 4x usable with YaRN."
    )


# ---------------------------------------------------------------------------
# Source scanners
# ---------------------------------------------------------------------------


def scan_ollama(root: Path) -> tuple[list[PEInfo], list[Path]]:
    out: list[PEInfo] = []
    failed: list[Path] = []
    manifests = root / "manifests"
    blobs = root / "blobs"
    if not manifests.exists() or not blobs.exists():
        return out, []
    for mf in manifests.rglob("*"):
        if not mf.is_file():
            continue
        try:
            with open(mf) as f:
                m = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if "layers" not in m:
            continue
        rel = mf.relative_to(manifests).parts
        if len(rel) < 2:
            continue
        tag = rel[-1]
        model_name = "/".join(rel[:-1])
        # strip "registry.ollama.ai/library/" prefix when present
        for prefix in ("registry.ollama.ai/library/", "registry.ollama.ai/"):
            if model_name.startswith(prefix):
                model_name = model_name[len(prefix):]
        for layer in m["layers"]:
            mt = layer.get("mediaType", "")
            if mt.endswith(".model") or mt == "application/vnd.ollama.image.model":
                digest = layer.get("digest", "")
                blob = blobs / digest.replace(":", "-")
                if not blob.exists():
                    continue
                meta = parse_gguf_metadata(blob)
                if meta is None:
                    failed.append(blob)
                    continue
                info = PEInfo(
                    source="ollama",
                    name=f"{model_name}:{tag}",
                    path=str(blob),
                    format="gguf",
                    **_pe_from_gguf(meta),
                )
                build_suggestions(info)
                out.append(info)
                break
    return out, failed


def scan_gguf_dir(root: Path, source: str) -> tuple[list[PEInfo], list[Path]]:
    out: list[PEInfo] = []
    failed: list[Path] = []
    if not root.exists():
        return out, []
    for path in root.rglob("*.gguf"):
        meta = parse_gguf_metadata(path)
        if meta is None:
            failed.append(path)
            continue
        try:
            rel = path.relative_to(root)
        except ValueError:
            rel = path
        info = PEInfo(
            source=source,
            name=str(rel),
            path=str(path),
            format="gguf",
            **_pe_from_gguf(meta),
        )
        build_suggestions(info)
        out.append(info)
    return out, failed


def scan_hf_cache(root: Path) -> tuple[list[PEInfo], list[Path]]:
    """Scan ~/.cache/huggingface/hub for HF/MLX/safetensors models (config.json)."""
    out: list[PEInfo] = []
    failed: list[Path] = []
    if not root.exists():
        return out, []
    for cfg in root.rglob("config.json"):
        # Only treat as a model if there's a weight file alongside it
        parent = cfg.parent
        has_weights = any(
            parent.glob(p) for p in ("*.safetensors", "*.bin", "*.npz", "*.gguf")
        )
        if not has_weights:
            continue
        try:
            pe = _pe_from_hf_config(cfg)
        except (OSError, json.JSONDecodeError):
            continue
        # Derive a friendly name from the HF cache layout: models--org--repo
        name = parent.name
        for part in cfg.parts:
            if part.startswith("models--"):
                name = part.replace("models--", "").replace("--", "/")
                break
        # Detect MLX: presence of *.npz or model.safetensors with mlx tag
        is_mlx = any(parent.glob("*.npz")) or any(parent.glob("weights.*.safetensors"))
        info = PEInfo(
            source="mlx" if is_mlx else "hf",
            name=name,
            path=str(parent),
            format="safetensors" if any(parent.glob("*.safetensors")) else "unknown",
            **pe,
        )
        build_suggestions(info)
        out.append(info)
    return out, failed


def scan_lmstudio(root: Path) -> tuple[list[PEInfo], list[Path]]:
    """LM Studio mixes GGUF and MLX/safetensors model dirs."""
    out: list[PEInfo] = []
    failed: list[Path] = []
    if not root.exists():
        return out, []
    gguf_records, gguf_failed = scan_gguf_dir(root, "lmstudio")
    out += gguf_records
    failed += gguf_failed
    # Also pick up MLX/HF-format dirs (config.json + weights)
    for cfg in root.rglob("config.json"):
        parent = cfg.parent
        if not any(parent.glob(p) for p in ("*.safetensors", "*.bin", "*.npz")):
            continue
        try:
            pe = _pe_from_hf_config(cfg)
        except (OSError, json.JSONDecodeError):
            continue
        try:
            rel = parent.relative_to(root)
        except ValueError:
            rel = parent
        info = PEInfo(
            source="lmstudio",
            name=str(rel),
            path=str(parent),
            format="safetensors",
            **pe,
        )
        build_suggestions(info)
        out.append(info)
    return out, failed


# ---------------------------------------------------------------------------
# Output formatters
# ---------------------------------------------------------------------------


def fmt_console(records: list[PEInfo]) -> str:
    if not records:
        return "(no models found)"
    lines: list[str] = []
    by_source: dict[str, list[PEInfo]] = {}
    for r in records:
        by_source.setdefault(r.source, []).append(r)

    for source, items in sorted(by_source.items()):
        lines.append(f"\n=== {source.upper()} ({len(items)} model{'s' if len(items)!=1 else ''}) ===")
        for r in sorted(items, key=lambda x: x.name):
            theta = f"{r.base_theta:,.0f}" if r.base_theta else "—"
            train_ctx = r.original_context or r.base_context
            base = f"{train_ctx:,}" if train_ctx else "—"
            active = f"{r.active_context:,}" if r.active_context else base
            scaling = (
                f"{r.scaling_type}×{r.scaling_factor}"
                if r.is_active_scaling and r.scaling_factor
                else ("base" if r.pe_type == "RoPE" else "—")
            )
            lines.append(f"\n  {r.name}  [{r.pe_type}, {r.architecture or '?'}]")
            lines.append(f"    theta:        {theta}")
            lines.append(f"    trained ctx:  {base}    active ctx:   {active}    scaling: {scaling}")
            if r.local_theta or r.sliding_window:
                local_theta = f"{r.local_theta:,.0f}" if r.local_theta else "—"
                sw = f"{r.sliding_window:,}" if r.sliding_window else "—"
                lines.append(f"    local θ:      {local_theta}    sliding window: {sw}")
            if r.rope_dim:
                lines.append(f"    rope dim: {r.rope_dim}")
            if r.yarn_params:
                kv = ", ".join(f"{k}={v}" for k, v in r.yarn_params.items())
                lines.append(f"    yarn params: {kv}")
            if r.longrope_params:
                parts = []
                for branch in ("short_factor", "long_factor"):
                    s = r.longrope_params.get(branch)
                    if s:
                        parts.append(
                            f"{branch}[len={s['len']}, "
                            f"min={s['min']:.3f}, max={s['max']:.3f}]"
                        )
                lines.append(f"    longrope: {' '.join(parts)}")
            if r.mrope_params:
                section = r.mrope_params.get("section", [])
                interleaved = r.mrope_params.get("interleaved")
                il = f"  interleaved={interleaved}" if interleaved is not None else ""
                lines.append(f"    mrope: section={section}{il}")
            if r.suggestions:
                lines.append("    NTK-aware extension (no finetune required for 2x):")
                for label, s in r.suggestions.items():
                    lines.append(
                        f"      {label} → ctx {s['target_ctx']:,}    theta {s['ntk_theta']:,}"
                    )
            for n in r.notes:
                lines.append(f"    note: {n}")
    return "\n".join(lines)


def fmt_markdown(records: list[PEInfo]) -> str:
    lines = ["# Positional-Encoding Scan Report", ""]
    # New columns (Local θ, Sliding Win, Scaling Extras) are appended at the
    # end so older consumers reading by column index for columns 1–10 keep
    # working. Adding columns is an additive schema change.
    lines.append(
        "| Source | Model | Type | Arch | Theta | Trained Ctx | Active Ctx | "
        "Scaling | NTK 2x θ | NTK 4x θ | Local θ | Sliding Win | Scaling Extras |"
    )
    lines.append("|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|")
    for r in sorted(records, key=lambda x: (x.source, x.name)):
        theta = f"{r.base_theta:,.0f}" if r.base_theta else "—"
        train_ctx = r.original_context or r.base_context
        base = f"{train_ctx:,}" if train_ctx else "—"
        active = f"{r.active_context:,}" if r.active_context else base
        scaling = (
            f"{r.scaling_type}×{r.scaling_factor}"
            if r.is_active_scaling and r.scaling_factor
            else ("base" if r.pe_type == "RoPE" else "—")
        )
        ntk2 = f"{r.suggestions['2x']['ntk_theta']:,.0f}" if r.suggestions else "—"
        ntk4 = f"{r.suggestions['4x']['ntk_theta']:,.0f}" if r.suggestions else "—"
        local_theta = f"{r.local_theta:,.0f}" if r.local_theta else "—"
        sw = f"{r.sliding_window:,}" if r.sliding_window else "—"
        extras_bits = []
        if r.yarn_params:
            extras_bits.append("; ".join(f"{k}={v}" for k, v in r.yarn_params.items()))
        if r.longrope_params:
            for branch in ("short_factor", "long_factor"):
                s = r.longrope_params.get(branch)
                if s:
                    extras_bits.append(
                        f"{branch}[len={s['len']},"
                        f"min={s['min']:.2f},max={s['max']:.2f}]"
                    )
        if r.mrope_params:
            section = r.mrope_params.get("section", [])
            extras_bits.append(f"mrope_section={section}")
        extras = " · ".join(extras_bits) if extras_bits else "—"
        lines.append(
            f"| {r.source} | {r.name} | {r.pe_type} | {r.architecture} | "
            f"{theta} | {base} | {active} | {scaling} | {ntk2} | {ntk4} | "
            f"{local_theta} | {sw} | {extras} |"
        )
    return "\n".join(lines) + "\n"


def fmt_json(records: list[PEInfo]) -> str:
    return json.dumps([asdict(r) for r in records], indent=2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


DEFAULT_PATHS = {
    "ollama":     [Path.home() / ".ollama" / "models"],
    "lmstudio":   [Path.home() / ".lmstudio" / "models",
                   Path.home() / ".cache" / "lm-studio" / "models"],
    "hf":         [Path.home() / ".cache" / "huggingface" / "hub"],
}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Scan installed models for positional-encoding metadata.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--path", action="append", default=[],
                    help="Extra directory to scan for GGUF/safetensors models (repeatable)")
    ap.add_argument("--save", metavar="FILE",
                    help="Write report to FILE; format chosen by --format")
    ap.add_argument("--format", choices=("console", "json", "md"), default="console",
                    help="Output/save format (default: console)")
    ap.add_argument("--no-default-paths", action="store_true",
                    help="Skip default Ollama/LM Studio/HF paths")
    ap.add_argument("--strict", action="store_true",
                    help="Exit non-zero if any scanned GGUF file has missing/unreadable headers")
    args = ap.parse_args()

    records: list[PEInfo] = []
    strict_failures: list[Path] = []

    if not args.no_default_paths:
        for root in DEFAULT_PATHS["ollama"]:
            recs, fails = scan_ollama(root)
            records += recs
            strict_failures += fails
        for root in DEFAULT_PATHS["lmstudio"]:
            recs, fails = scan_lmstudio(root)
            records += recs
            strict_failures += fails
        for root in DEFAULT_PATHS["hf"]:
            recs, fails = scan_hf_cache(root)
            records += recs
            strict_failures += fails

    for p in args.path:
        root = Path(p).expanduser()
        recs, fails = scan_gguf_dir(root, "path")
        records += recs
        strict_failures += fails
        recs, fails = scan_hf_cache(root)
        records += recs
        strict_failures += fails

    # Dedupe by (source, path)
    seen = set()
    unique: list[PEInfo] = []
    for r in records:
        key = (r.source, r.path)
        if key in seen:
            continue
        seen.add(key)
        unique.append(r)
    records = unique

    # Always print to console
    print(fmt_console(records))

    if args.save:
        if args.format == "json":
            payload = fmt_json(records)
        elif args.format == "md":
            payload = fmt_markdown(records)
        else:
            payload = fmt_console(records)
        Path(args.save).expanduser().write_text(payload)
        print(f"\nSaved {args.format} report to {args.save}")

    print(f"\nTotal: {len(records)} model{'s' if len(records)!=1 else ''}")

    if args.strict and strict_failures:
        print(
            f"\nStrict mode: {len(strict_failures)} GGUF file(s) with "
            "missing/unreadable headers:",
            file=sys.stderr,
        )
        for f in sorted(strict_failures):
            print(f"  {f}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
