"""Export a txtcaptcha checkpoint to ONNX and check it against PyTorch.

The ONNX graph takes ``image`` with shape ``(batch, 3, 32, width)`` (float32,
RGB in [0, 1], NCHW; batch and width are dynamic) and returns ``logits``
with shape ``(T, batch, 1 + len(vocab))``, where ``T = width // 4`` and
index 0 is the CTC blank. Decoding (mask, CTC collapse, fixed length) is
left to the caller.

``--check DIR`` decodes every labeled image in DIR with PyTorch and with
onnxruntime (same preprocessing, ``mask='[0-9a-f]'``) and prints both
accuracies, greedy and fixed-length.

Needs ``onnx`` and ``onnxruntime`` (not package dependencies)::

    uv run --with onnx --with onnxruntime python scripts/tjma/export_onnx.py \\
        notebooks/txtcaptcha_tjma.pt notebooks/txtcaptcha_tjma.onnx \\
        --check notebooks/data/tjma_dev
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from txtcaptcha import load_model  # noqa: E402
from txtcaptcha.dataset import _label_from_path, _list_files, decode_indices, transform_image  # noqa: E402
from txtcaptcha.decrypt import _apply_mask, _ctc_decode_fixed_length, _resolve_mask  # noqa: E402


class _MeanOverHeight(torch.nn.Module):
    """Same result as ``AdaptiveAvgPool2d((1, None))``, exportable with a
    dynamic width."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=2, keepdim=True)


def export(model, out: Path, opset: int) -> None:
    model.eval()
    model.collapse = _MeanOverHeight()
    dummy = torch.rand(2, 3, 32, 109)
    torch.onnx.export(
        model, (dummy,), str(out),
        input_names=["image"], output_names=["logits"],
        dynamic_axes={"image": {0: "batch", 3: "width"}, "logits": {0: "T", 1: "batch"}},
        opset_version=opset, dynamo=False,
    )
    meta = {
        "input": {"name": "image", "shape": ["batch", 3, 32, "width"], "dtype": "float32",
                  "layout": "NCHW, RGB, values in [0, 1]"},
        "output": {"name": "logits", "shape": ["T", "batch", 1 + len(model.vocab)],
                   "blank_index": 0},
        "vocab": "".join(model.vocab),
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def decode(logits: torch.Tensor, vocab, length=None):
    """logits (T, B, C) already masked -> list of strings."""
    out = []
    if length is None:
        for row in logits.argmax(-1).transpose(0, 1):
            out.append(decode_indices(row.tolist(), vocab, collapse=True))
    else:
        lp = torch.log_softmax(logits, -1).numpy()
        for b in range(lp.shape[1]):
            out.append(decode_indices(_ctc_decode_fixed_length(lp[:, b], length), vocab))
    return out


def _plain_bilinear(files, height: int = 32) -> torch.Tensor:
    """Resize without antialiasing (closer to a default canvas drawImage)."""
    from PIL import Image

    ts = []
    for f in files:
        img = torch.from_numpy(np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) / 255)
        img = img.permute(2, 0, 1)[None]
        w = max(1, int(round(img.shape[-1] * height / img.shape[-2])))
        ts.append(torch.nn.functional.interpolate(img, size=(height, w), mode="bilinear",
                                                  align_corners=False, antialias=False)[0])
    return torch.stack(ts)


def check(model, onnx_paths, data: Path, mask: str, length: int) -> None:
    import onnxruntime as ort

    sessions = {p.name: ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
                for p in onnx_paths}
    files = [p for p in _list_files(data) if _label_from_path(p)]
    golds = [_label_from_path(p) for p in files]
    allowed = _resolve_mask(mask, model.vocab, True)
    res: dict = {}
    max_diff = 0.0
    with torch.no_grad():
        for i in range(0, len(files), 64):
            x = transform_image(files[i:i + 64])
            lt = model(x)
            outs = [("torch", lt)]
            for name, sess in sessions.items():
                lo = torch.from_numpy(sess.run(["logits"], {"image": x.numpy()})[0])
                if name == onnx_paths[0].name:
                    max_diff = max(max_diff, float((lt - lo).abs().max()))
                outs.append((name, lo))
            xn = _plain_bilinear(files[i:i + 64]).numpy()
            sess0 = sessions[onnx_paths[0].name]
            outs.append((onnx_paths[0].name + " (resize sem antialias)",
                         torch.from_numpy(sess0.run(["logits"], {"image": xn})[0])))
            for name, lg in outs:
                res.setdefault(f"{name}_greedy", [])
                res.setdefault(f"{name}_fixed", [])
                lg = _apply_mask(lg, allowed)
                res[f"{name}_greedy"] += decode(lg, model.vocab)
                res[f"{name}_fixed"] += decode(lg, model.vocab, length)
    print(f"n={len(golds)} max |logit diff|={max_diff:.2e}")
    for k, preds in res.items():
        acc = np.mean([p == g for p, g in zip(preds, golds)])
        print(f"{k:50s} acc={acc:.3f}")
    same = all(a == b for a, b in zip(res["torch_fixed"], res[f"{onnx_paths[0].name}_fixed"]))
    print("identical fixed-length predictions:", same)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--check", type=Path, default=None)
    p.add_argument("--mask", default="[0-9a-f]")
    p.add_argument("--length", type=int, default=5)
    p.add_argument("--int8", action="store_true", help="also write a dynamically quantized <out>.int8.onnx")
    args = p.parse_args(argv)
    export(load_model(args.checkpoint, map_location="cpu"), args.out, args.opset)
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    paths = [args.out]
    if args.int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        q = args.out.with_suffix(".int8.onnx")
        quantize_dynamic(str(args.out), str(q), weight_type=QuantType.QInt8)
        print(f"wrote {q} ({q.stat().st_size / 1e6:.1f} MB)")
        paths.append(q)
    if args.check:  # compare against the untouched checkpoint
        check(load_model(args.checkpoint, map_location="cpu"), paths, args.check,
              args.mask, args.length)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
