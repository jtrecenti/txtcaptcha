"""Fine-tune a txtcaptcha CRNN on a weighted mix of labeled folders.

Each ``--data DIR:WEIGHT`` adds a folder of ``<id>_<label>.<ext>`` files; a
batch draws images from the folders in proportion to their weights, so a few
hundred real TJMA captchas can be mixed with synthetic ones and with the
original corpus (to keep the other sites working).

Usage
-----

    python scripts/tjma/train.py \\
        --init notebooks/txtcaptcha_unified.pt \\
        --data notebooks/data/tjma_synth:1 \\
        --data notebooks/data/tjma:2 \\
        --data notebooks/data_merged:1 \\
        --steps 2000 --out notebooks/txtcaptcha_tjma.pt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from txtcaptcha import load_model, save_model  # noqa: E402
from txtcaptcha.dataset import BLANK_INDEX, CaptchaDataset, pad_collate  # noqa: E402
from txtcaptcha.model import CRNN  # noqa: E402


class Augmented(Dataset):
    """Small random affine jitter (white fill) on top of a labeled dataset."""

    def __init__(self, base: Dataset):
        self.base = base
        self.tf = T.RandomAffine(degrees=4, translate=(0.04, 0.1), scale=(0.9, 1.1), shear=5, fill=1.0)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx):
        img, target = self.base[idx]
        return self.tf(img), target


def parse_data(spec: str):
    path, _, weight = spec.rpartition(":")
    if not path or not weight.replace(".", "", 1).isdigit():
        return Path(spec), 1.0
    return Path(path), float(weight)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Fine-tune a CRNN on a weighted mix of folders")
    p.add_argument("--init", type=Path, default=None, help="checkpoint to start from")
    p.add_argument("--data", action="append", required=True, help="DIR[:WEIGHT]")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--augment", action="store_true", help="random affine jitter on every image")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_model(args.init, map_location="cpu") if args.init else CRNN()
    model = model.to(device)
    vocab = model.vocab

    datasets, weights = [], []
    for spec in args.data:
        path, w = parse_data(spec)
        ds = CaptchaDataset(path, vocab=vocab)
        datasets.append(Augmented(ds) if args.augment else ds)
        weights += [w / len(ds)] * len(ds)
        print(f"{path}: {len(ds)} images, weight {w}")
    full = ConcatDataset(datasets)
    sampler = WeightedRandomSampler(
        weights, num_samples=args.steps * args.batch_size, replacement=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    loader = DataLoader(full, batch_size=args.batch_size, sampler=sampler, collate_fn=pad_collate,
                        num_workers=args.num_workers)

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)
    loss_fn = torch.nn.CTCLoss(blank=BLANK_INDEX, zero_infinity=True)
    t0, running = time.time(), 0.0
    for step, (images, targets, lengths) in enumerate(loader, 1):
        images, targets, lengths = images.to(device), targets.to(device), lengths.to(device)
        log_probs = model(images).log_softmax(-1)
        T, B = log_probs.shape[:2]
        loss = loss_fn(log_probs, targets, torch.full((B,), T, dtype=torch.long, device=device), lengths)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        running += loss.item()
        if step % args.log_every == 0:
            print(f"step {step}/{args.steps} loss={running / args.log_every:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            running = 0.0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_model(model.cpu(), args.out)
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
