"""Synthetic TJMA-like captchas for pretraining.

The TJMA Jurisconsult captcha (``apijuris.tjma.jus.br/v1/util/gera_captcha``)
is a 150x44 JPEG made with PHP GD: five lowercase hexadecimal characters in a
thin font, each slightly rotated, plus 2x2 black dots, one long diagonal line
and one roughly horizontal line through the text. This module draws images
in the same spirit with several system fonts, so the CRNN sees the layout
before it is fine-tuned on real, oracle-verified captchas.

Usage
-----

    python scripts/tjma/synth.py --n 20000 --out notebooks/data/tjma_synth
"""
from __future__ import annotations

import argparse
import os
import random
import uuid
from pathlib import Path
from typing import List, Optional

from PIL import Image, ImageDraw, ImageFont

ALPHABET = "0123456789abcdef"
WIDTH, HEIGHT = 150, 44

_FONT_CANDIDATES = [
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/cour.ttf",
    "C:/Windows/Fonts/courbd.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/segoeuil.ttf",
    "C:/Windows/Fonts/calibri.ttf",
    "C:/Windows/Fonts/calibril.ttf",
    "C:/Windows/Fonts/l_10646.ttf",
    "C:/Windows/Fonts/tahoma.ttf",
    "C:/Windows/Fonts/verdana.ttf",
    "C:/Windows/Fonts/consola.ttf",
    "C:/Windows/Fonts/lucon.ttf",
    "C:/Windows/Fonts/comic.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
]


def available_fonts() -> List[str]:
    fonts = [f for f in _FONT_CANDIDATES if os.path.exists(f)]
    try:  # matplotlib ships DejaVu on every platform
        import matplotlib

        base = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
        fonts += [str(base / n) for n in ("DejaVuSans.ttf", "DejaVuSansMono.ttf")]
    except ImportError:
        pass
    if not fonts:
        raise RuntimeError("No TrueType font found for synthetic captchas")
    return fonts


def random_label(rng: random.Random, length: int = 5) -> str:
    return "".join(rng.choice(ALPHABET) for _ in range(length))


def draw_captcha(label: str, rng: random.Random, fonts: List[str]) -> Image.Image:
    img = Image.new("L", (WIDTH, HEIGHT), 255)
    font_path = rng.choice(fonts)
    size = rng.randint(20, 27)
    font = ImageFont.truetype(font_path, size)
    gap = rng.uniform(17, 22)
    x = rng.uniform(15, 32)
    base_y = rng.uniform(6, 16)
    ink = rng.randint(0, 40)
    for ch in label:
        glyph = Image.new("L", (size * 2, size * 2), 0)
        ImageDraw.Draw(glyph).text((size // 2, size // 4), ch, font=font, fill=255)
        glyph = glyph.rotate(rng.uniform(-25, 25), resample=Image.BILINEAR)
        y = base_y + rng.uniform(-3, 3)
        img.paste(ink, (int(x - size // 2), int(y - size // 4)), glyph)
        x += gap + rng.uniform(-2, 2)

    d = ImageDraw.Draw(img)
    # horizontal-ish strike line across (part of) the text
    if rng.random() < 0.9:
        y0 = rng.uniform(12, 30)
        x0 = rng.uniform(5, 50)
        x1 = rng.uniform(90, 150)
        d.line([(x0, y0), (x1, y0 + rng.uniform(-4, 4))], fill=0, width=1)
    # long diagonal line
    if rng.random() < 0.9:
        if rng.random() < 0.5:
            pts = [(rng.uniform(-20, 40), rng.uniform(30, 50)), (rng.uniform(100, 170), rng.uniform(-5, 15))]
        else:
            pts = [(rng.uniform(-20, 40), rng.uniform(-5, 15)), (rng.uniform(100, 170), rng.uniform(30, 50))]
        d.line(pts, fill=0, width=1)
    # 2x2 black dots
    for _ in range(rng.randint(60, 160)):
        px, py = rng.randrange(-1, WIDTH), rng.randrange(-1, HEIGHT)
        d.rectangle([px, py, px + 1, py + 1], fill=0)
    return img.convert("RGB")


def generate(n: int, out: Path, seed: int = 0, fonts: Optional[List[str]] = None) -> None:
    rng = random.Random(seed)
    fonts = fonts or available_fonts()
    out.mkdir(parents=True, exist_ok=True)
    for _ in range(n):
        label = random_label(rng)
        img = draw_captcha(label, rng, fonts)
        quality = rng.choice([75, 90, 100])
        img.save(out / f"synth{uuid.UUID(int=rng.getrandbits(128)).hex[:12]}_{label}.jpg", quality=quality)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--out", type=Path, default=Path("notebooks/data/tjma_synth"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    generate(args.n, args.out, seed=args.seed)
    print(f"{args.n} images written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
