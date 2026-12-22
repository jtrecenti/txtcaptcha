"""Compare checkpoints on the original datasets (regression check).

Same protocol as ``docs/notebooks/eval_per_dataset.ipynb``: a fixed random
sample of ``--n`` labeled files per dataset (seed 0), greedy decoding,
case-insensitive exact match. Optionally adds a folder of labeled TJMA
captchas, decoded with ``mask='[0-9a-f]', length=5``.

Usage
-----

    python scripts/tjma/eval_datasets.py notebooks/txtcaptcha_unified.pt \\
        notebooks/txtcaptcha_tjma.pt --tjma notebooks/data/tjma_test
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from txtcaptcha import available_datasets, decrypt, load_model, sequence_accuracy  # noqa: E402
from txtcaptcha.dataset import _label_from_path, _list_files  # noqa: E402


def sample(root: Path, n: int, seed: int = 0):
    files = [p for p in _list_files(root) if _label_from_path(p) is not None]
    rng = random.Random(seed)
    files = rng.sample(files, min(n, len(files)))
    return files, [_label_from_path(p).lower() for p in files]


def batched_decrypt(files, model, bs=100, **kw):
    out = []
    for i in range(0, len(files), bs):
        out += decrypt(files[i:i + bs], model=model, **kw)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("checkpoints", nargs="+", type=Path)
    p.add_argument("--data-root", type=Path, default=Path("notebooks/data"))
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--tjma", type=Path, default=None)
    args = p.parse_args(argv)

    models = {c.stem: load_model(c, map_location="cpu") for c in args.checkpoints}
    print("dataset".ljust(10) + "".join(k[:22].rjust(24) for k in models))
    for name in available_datasets():
        if name == "tjma" or not (args.data_root / name).is_dir():
            continue  # tjma needs mask/length: use --tjma
        files, golds = sample(args.data_root / name, args.n)
        row = name.ljust(10)
        for m in models.values():
            preds = batched_decrypt(files, m, case_sensitive=False)
            row += f"{sequence_accuracy(preds, golds):24.3f}"
        print(row, flush=True)
    if args.tjma:
        files, golds = sample(args.tjma, 100000)
        row = f"tjma(n={len(files)})".ljust(10)
        for m in models.values():
            preds = batched_decrypt(files, m, mask="[0-9a-f]", length=5)
            row += f"{sequence_accuracy(preds, golds):24.3f}"
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
