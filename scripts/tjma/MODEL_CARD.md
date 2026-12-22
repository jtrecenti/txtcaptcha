---
license: mit
library_name: pytorch
pipeline_tag: image-to-text
base_model: jtrecenti/txtcaptcha-crnn
tags:
  - captcha
  - crnn
  - ctc
  - ocr
  - pytorch
  - brazilian-courts
language:
  - pt
---

# txtcaptcha CRNN for the TJMA Jurisconsult captcha

Fine-tuned version of
[`jtrecenti/txtcaptcha-crnn`](https://huggingface.co/jtrecenti/txtcaptcha-crnn)
for the text captcha of the jurisprudence search of the Tribunal de Justiça
do Maranhão (`jurisconsult.tjma.jus.br`, API `apijuris.tjma.jus.br`): five
lowercase hexadecimal characters on a 150x44 JPEG with dot noise and two
lines.

## Usage

```python
from txtcaptcha import decrypt

decrypt("captcha.jpg", model="{repo_id}", mask="[0-9a-f]", length=5)
```

Always pass `mask="[0-9a-f]"` and `length=5`: the model keeps the full
`0-9a-zA-Z` vocabulary of the base model.

## Training data

2,146 captchas downloaded from the live API on 2026-12-22 and labeled with
the answer the server embeds in the captcha JWT (32 of those labels were
checked against the server; all accepted). 1,946 were used for training and
200 kept for development.

Fine-tuning: 10,000 steps of batch 64 from the unified checkpoint, AdamW,
one-cycle learning rate up to 5e-4, small random affine jitter. Scripts and
the full recipe: `scripts/tjma/` in
[jtrecenti/txtcaptcha](https://github.com/jtrecenti/txtcaptcha).

## Accuracy

- Development set (200 held-out captchas): 98.5% exact match.
- Live server, 200 fresh captchas on 2026-12-22 (17:54 to 18:29 BRT), each
  prediction sent to the server, which accepts or rejects it: **93.0%**
  (186/200). This is the number to expect; the development set turned out
  easier than fresh captchas (other candidates also dropped 3 to 5 points).
  The server rejects a wrong answer, so retry with a new captcha.

## Limitations

Only for the TJMA captcha. It was fine-tuned without replaying the original
datasets, so do not use it for the other sites; use
`jtrecenti/txtcaptcha-crnn` for those.

## License

MIT.
