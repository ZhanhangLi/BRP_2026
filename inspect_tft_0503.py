"""
inspect_tft_0503.py

Diagnostic script: prints how the loaded TFT model is laid out internally so
we can figure out where the per-categorical embeddings actually live.

Run on Windows:
    python inspect_tft_0503.py
"""
from __future__ import annotations
import sys
from pathlib import Path

import torch.nn as nn
from pytorch_forecasting import TemporalFusionTransformer

CKPT_DIR = Path(__file__).resolve().parent / "outputs" / "tft_checkpoints_0503"
ckpts = sorted(CKPT_DIR.glob("*.ckpt"), key=lambda p: p.stat().st_mtime)
if not ckpts:
    sys.exit(f"No checkpoint under {CKPT_DIR}")
ckpt = ckpts[-1]
print(f"Loading {ckpt}")
m = TemporalFusionTransformer.load_from_checkpoint(str(ckpt))

print("\n=== nn.Module children of the TFT (top level) ===")
for name, mod in m.named_children():
    print(f"  {name}: {type(mod).__name__}")

print("\n=== All nn.Embedding modules anywhere in the TFT ===")
n_emb = 0
for name, mod in m.named_modules():
    if isinstance(mod, nn.Embedding):
        n_emb += 1
        print(f"  {name}  shape={tuple(mod.weight.shape)}")
print(f"  total: {n_emb}")

print("\n=== input_embeddings inspection (if present) ===")
if hasattr(m, "input_embeddings"):
    ie = m.input_embeddings
    print(f"  type(input_embeddings) = {type(ie).__name__}")
    pub = [a for a in dir(ie) if not a.startswith("_")]
    print(f"  public attrs/methods: {pub}")
    if hasattr(ie, "embeddings"):
        inner = ie.embeddings
        print(f"  ie.embeddings type = {type(inner).__name__}")
        try:
            keys = list(inner.keys())
            print(f"  ie.embeddings keys = {keys}")
            for k in keys:
                v = inner[k]
                shape = tuple(v.weight.shape) if hasattr(v, "weight") else None
                print(f"    [{k!r}] -> {type(v).__name__}  shape={shape}")
        except Exception as exc:
            print(f"  ie.embeddings keys error: {exc}")
    try:
        nc = ie.named_children()
        print("  ie.named_children():")
        for cn, cm in nc:
            print(f"    {cn}: {type(cm).__name__}")
    except Exception as exc:
        print(f"  ie.named_children error: {exc}")
else:
    print("  (no input_embeddings attribute)")

print("\n=== hparams sanity check ===")
hp = getattr(m, "hparams", {})
for key in ("static_categoricals", "static_reals",
            "time_varying_categoricals_encoder",
            "time_varying_categoricals_decoder",
            "embedding_sizes"):
    if key in hp:
        print(f"  hparams[{key!r}] = {hp[key]}")

print("\nDone. Paste this whole output back so the extractor can be fixed.")
