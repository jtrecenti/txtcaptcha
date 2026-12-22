"""Collect labeled TJMA captchas and measure a model against the live server.

The Jurisconsult API (``apijuris.tjma.jus.br``) serves its text captcha as
``{"response": {"captcha": {"tokenCaptcha": <JWT>, "imagem": <hex>}}}``:

- ``imagem`` is the hex encoding of a base64 string holding a JPEG;
- the JWT payload is ``{"value": base64('"<unix time>.<answer>"')}``, so
  every captcha arrives already labeled (checked against the server on
  2026-12-22).

The search endpoint checks the captcha text *before* the Google reCAPTCHA
token, so sending a fake ``tokenG`` tells whether the text is right:
HTTP 400 ``incorrect_captcha`` (wrong) or HTTP 403 ``invalid_captcha_g``
(right). Each ``tokenCaptcha`` is good for one attempt.

The portal blocks the IP for a while after bursts ("PJe: Acesso Negado
[403]" with HTTP 200, ``gera_captcha`` 404). Requests are spaced by
``--sleep`` (default 6 s, minimum 4 s) and the loop stops at the first sign
of blocking. Every attempt is appended to a JSONL log.

Subcommands
-----------

``collect``: download captchas and save them as ``<out>/tjma<id>_<answer>.jpg``
(one request per image). ``--verify-every K`` also sends every K-th answer
to the server, to keep checking that the JWT label is right.

``eval``: download captchas, decode them with a model
(``mask='[0-9a-f]', length=5``) and send the model's text to the server.
The server's verdict is the measurement; the JWT answer is logged only to
inspect errors. Images are saved with their JWT label to ``--out``.

    python scripts/tjma/oracle.py collect --n 300 --out notebooks/data/tjma
    python scripts/tjma/oracle.py eval --model notebooks/txtcaptcha_tjma.pt \\
        --n 100 --out notebooks/data/tjma_eval
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import re
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Optional, Tuple

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from txtcaptcha import decrypt, load_model  # noqa: E402

API = "https://apijuris.tjma.jus.br/v1"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    ),
    "Origin": "https://jurisconsult.tjma.jus.br",
    "Referer": "https://jurisconsult.tjma.jus.br/",
}
CHECK_PARAMS = {
    "chave": "dano moral", "sistema": "0", "tipoPesquisa": "1", "relator": "0",
    "revisor": "0", "camara": "0", "condicao": "3", "classe": "0",
    "checkForm": "1", "dtaInicio": "2024-01-01", "dtaFim": "2024-12-31",
    "inicioPagina": "1", "fimPagina": "20", "tokenG": "falso",
    "keyId": "cf70bdaf271e5e3c8495a92b8e57ace0",
}
MASK = "[0-9a-f]"
LENGTH = 5
_ANSWER_RE = re.compile(r"^[0-9a-f]{5}$")


class Blocked(Exception):
    pass


def _looks_blocked(resp: requests.Response) -> bool:
    return "Acesso Negado" in resp.text[:2000] or resp.status_code in (404, 429)


def jwt_answer(token: str) -> Optional[str]:
    """Answer embedded in the captcha JWT, or None if the format changed."""
    try:
        payload = token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        value = json.loads(base64.b64decode(claims["value"]))
        answer = str(value).rsplit(".", 1)[1]
    except Exception:  # noqa: BLE001 — any parse failure means "unknown"
        return None
    return answer if _ANSWER_RE.match(answer) else None


def fetch(session: requests.Session) -> Tuple[str, bytes]:
    r = session.get(f"{API}/util/gera_captcha", timeout=30)
    if _looks_blocked(r):
        raise Blocked(f"gera_captcha HTTP {r.status_code}: {r.text[:120]!r}")
    r.raise_for_status()
    c = r.json()["response"]["captcha"]
    return c["tokenCaptcha"], base64.b64decode(bytes.fromhex(c["imagem"]))


def check(session: requests.Session, token: str, text: str) -> str:
    r = session.get(
        f"{API}/sg/jurisprudencias/processos", params=CHECK_PARAMS,
        headers={"Authorization": f"Bearer {token} {text}"}, timeout=30,
    )
    body = r.text[:300]
    if "invalid_captcha_g" in body:
        return "right"
    if "incorrect_captcha" in body:
        return "wrong"
    if _looks_blocked(r):
        raise Blocked(f"check HTTP {r.status_code}: {body[:120]!r}")
    return f"other:{r.status_code}:{body[:80]}"


def _log(log: Path, rec: dict) -> None:
    rec = {"time": dt.datetime.now().isoformat(timespec="seconds"), **rec}
    with log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


def run(mode: str, model_path: Optional[Path], n: int, out: Path, log: Path,
        sleep: float, verify_every: int) -> int:
    model = load_model(model_path, map_location="cpu") if model_path else None
    out.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update(HEADERS)
    counts: dict = {}
    for i in range(n):
        rec = {"mode": mode}
        try:
            token, jpeg = fetch(session)
            answer = jwt_answer(token)
            rec["answer"] = answer
            text = None
            if mode == "eval":
                with tempfile.TemporaryDirectory() as tmp:
                    f = Path(tmp) / "c.jpg"
                    f.write_bytes(jpeg)
                    text = decrypt([str(f)], model=model, mask=MASK, length=LENGTH)[0]
                rec.update(model=str(model_path), guess=text)
            elif verify_every and i % verify_every == 0 and answer:
                text = answer
            if text is not None:
                time.sleep(sleep)
                rec["result"] = check(session, token, text)
        except Blocked as e:
            print(f"BLOCKED after {i} captchas: {e}", flush=True)
            _log(log, {"mode": mode, "result": "blocked", "detail": str(e)})
            print(json.dumps(counts))
            return 2
        except (requests.RequestException, ValueError, KeyError) as e:
            print(f"{i} error: {e!r}", flush=True)
            _log(log, {**rec, "result": f"error:{type(e).__name__}"})
            time.sleep(sleep)
            continue
        cid = uuid.uuid4().hex[:12]
        name = f"tjma{cid}_{answer}.jpg" if answer else f"tjma{cid}.jpg"
        (out / name).write_bytes(jpeg)
        rec["file"] = name
        key = rec.get("result", "saved")
        counts[key] = counts.get(key, 0) + 1
        _log(log, rec)
        print(i, answer, rec.get("guess", ""), rec.get("result", ""), flush=True)
        time.sleep(sleep)
    print(json.dumps(counts))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Collect/evaluate TJMA captchas against the server")
    p.add_argument("mode", choices=["collect", "eval"])
    p.add_argument("--model", type=Path, default=None, help="txtcaptcha checkpoint (.pt) for eval")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--out", type=Path, default=Path("notebooks/data/tjma"))
    p.add_argument("--log", type=Path, default=Path("notebooks/data/tjma_oracle.jsonl"))
    p.add_argument("--sleep", type=float, default=6.0, help="seconds between requests (>= 4)")
    p.add_argument("--verify-every", type=int, default=0,
                   help="collect: check every K-th JWT answer on the server (0 = never)")
    args = p.parse_args(argv)
    if args.sleep < 4:
        p.error("--sleep must be at least 4 seconds")
    if args.mode == "eval" and args.model is None:
        p.error("eval needs --model")
    return run(args.mode, args.model, args.n, args.out, args.log, args.sleep, args.verify_every)


if __name__ == "__main__":
    raise SystemExit(main())
