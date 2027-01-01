"""A Kev LoRA checkpoint as a standalone mlx-lm model folder: the base with the adapter folded in, optionally quantized.

    uv run --extra mlx python -m kev.mlx_export --run jaredpalmer/kev-9b@<sha> --out runs/mlx/kev-9b-8bit --bits 8
    tok, model = kev.mlx_export.load("runs/mlx/kev-9b-8bit")     # an MLXDecisionModel, the serving interface

Built entirely on Metal/CPU in the base's stored dtype, so the peak is the bf16 base (~18 GB for Kev-9B) plus one
tensor: no fp32 copy of the backbone (scripts/merge_lora_checkpoint.py builds one, 36 GB for Kev-9B). The merge is
kev.mlx_model.merge_lora, the arithmetic the MLX LoRA path serves with (fp32 on the CPU, one rounding), so the bf16
folder holds exactly the weights `Checkpoint(run).load` on MLX would build; the base's fp32 tensors (A_log and the
gated-norm weight of each DeltaNet layer) stay fp32. --bits quantizes with mlx-lm's own quantize_model (affine, the
model's own quant_predicate), so the folder is a regular mlx-lm model: mlx_lm.utils.load_model reads it, and the
quantization is in config.json. The pointer head is head.pt unchanged (fp32, torch, with its temperature); the tokenizer
is the base's. kev_mlx.json records what was built from what.
"""
import argparse, json, shutil, time
from pathlib import Path

from .checkpoint import Checkpoint, read_meta, resolve_run
from .model import load_tokenizer, pad_id

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json", "vocab.json", "merges.txt")


def export(run, out, bits=None, group_size=64):
    import mlx.core as mx
    from mlx_lm.utils import load_model, quantize_model, save_config, save_model
    from .mlx_model import CACHE_LIMIT, merge_lora

    ck = Checkpoint(run)
    if ck.full: raise ValueError(f"{run} is a full-weight checkpoint; export takes a LoRA checkpoint")
    if not ck.hybrid_base(): raise ValueError(f"{ck.meta.base} is attention-only; the MLX backend is for the hybrid (Qwen3.5) bases")
    out = Path(out)
    if out.exists(): raise FileExistsError(f"{out} exists")
    t0 = time.time()
    mx.set_cache_limit(CACHE_LIMIT)
    base = Path(resolve_run(f"{ck.meta.base}@{ck.meta.base_revision or ''}"))
    lm, config = load_model(base)
    merged = merge_lora(lm, ck.path)
    if bits:
        lm, config = quantize_model(lm, config, group_size, bits)
    out.mkdir(parents=True)
    save_model(out, lm, donate_model=True)
    save_config(config, out / "config.json")
    shutil.copy(ck.file("head.pt"), out / "head.pt")
    for name in TOKENIZER_FILES:
        if (base / name).exists(): shutil.copy(base / name, out / name)
    for name in ("README.md", "provenance.json"):   # the source checkpoint's card and provenance, for the licence and lineage
        if ck.file(name).exists(): shutil.copy(ck.file(name), out / f"source-{name}")
    info = {"source": ck.requested, "base": ck.meta.base, "base_revision": ck.meta.base_revision, "merged_tensors": merged,
            "quantization": {"bits": bits, "group_size": group_size, "mode": "affine"} if bits else None,
            "weights_bytes": sum(p.stat().st_size for p in out.glob("*.safetensors")),
            "peak_memory_bytes": mx.get_peak_memory(), "seconds": round(time.time() - t0, 1)}
    (out / "kev_mlx.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def load(path, temperature=None):
    """-> (tokenizer, MLXDecisionModel) from an export folder, in eval mode with its pointer head and temperature."""
    from .mlx_model import MLXDecisionModel, load_base
    path = Path(path)
    meta = read_meta(path)
    tok = load_tokenizer(str(path))
    model = MLXDecisionModel(load_base(path), pad_id(tok), head_dim=meta.head_dim)
    model.head.load_state_dict(meta.head); model.eval()
    model.head.temperature = meta.temperature if temperature is None else temperature
    return tok, model


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="LoRA checkpoint directory or Hub id[@rev] (pin the revision)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bits", type=int, choices=[4, 8], help="quantize the backbone (affine); default: keep the base's dtype")
    ap.add_argument("--group_size", type=int, default=64)
    a = ap.parse_args()
    print(json.dumps(export(a.run, a.out, a.bits, a.group_size), indent=2), flush=True)


if __name__ == "__main__":
    main()
