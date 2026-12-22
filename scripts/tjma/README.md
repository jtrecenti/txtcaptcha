# Captcha do TJMA (Jurisconsult)

Scripts usados para treinar e medir o modelo que lê o captcha de texto da
pesquisa de jurisprudência do TJMA (`jurisconsult.tjma.jus.br`).

## O captcha

- `GET https://apijuris.tjma.jus.br/v1/util/gera_captcha` responde
  `{"response": {"captcha": {"tokenCaptcha": "<JWT>", "imagem": "<texto>"}}}`.
- `imagem` é o hexadecimal de um texto base64 que contém um JPEG:
  `base64.b64decode(bytes.fromhex(imagem))`. A fonte `tjma` de
  `download_captchas` já faz essa conversão.
- A imagem tem 150x44 pixels, feita pelo PHP GD: **5 caracteres
  hexadecimais minúsculos** (`[0-9a-f]`) em fonte fina, com pontos 2x2, uma
  linha diagonal e um risco horizontal sobre o texto.
- O JWT traz a resposta: o payload é `{"value": base64('"<unix>.<resposta>"')}`.
  Por isso cada captcha baixado já vem rotulado (`oracle.py` usa isso para
  montar o conjunto de treino).
- A busca (`/v1/sg/jurisprudencias/processos`, cabeçalho
  `Authorization: Bearer <tokenCaptcha> <texto>`) confere o texto antes do
  token do reCAPTCHA: texto errado dá HTTP 400 `incorrect_captcha`, texto
  certo dá HTTP 403 `invalid_captcha_g` quando o `tokenG` é falso. Esse é o
  oráculo usado na medição final.
- Depois de rajadas de pedidos o portal bloqueia o IP por algum tempo
  ("PJe: Acesso Negado [403]" com HTTP 200). Com 5 s entre pedidos não houve
  bloqueio em cerca de 2.400 pedidos (22/12/2026).

## Uso

```python
from txtcaptcha import decrypt

decrypt("captcha.jpg", model="jtrecenti/txtcaptcha-crnn-tjma",
        mask="[0-9a-f]", length=5)
```

Os pesos estão em
[`jtrecenti/txtcaptcha-crnn-tjma`](https://huggingface.co/jtrecenti/txtcaptcha-crnn-tjma)
(tag `v0.2.0`) e as imagens rotuladas em `download_dataset("tjma", "data")`,
com as subpastas `train/` (1.946), `dev/` (200) e `test/` (as 200 da
medição no servidor). `mask="[0-9a-f]"` e `length=5` são necessários: o modelo mantém o
vocabulário completo `0-9a-zA-Z` do modelo unificado.

## Scripts

| Script | O que faz |
|---|---|
| `oracle.py collect` | Baixa captchas e grava `tjma<id>_<resposta>.jpg` com a resposta do JWT; `--verify-every K` confere uma a cada K no servidor. |
| `oracle.py eval` | Baixa captchas novos, lê com o modelo e manda a leitura ao servidor. O veredito do servidor é a medida. |
| `train.py` | Ajuste fino a partir do modelo unificado, misturando pastas com pesos; `--aug-data` aplica pequenas transformações afins. Usa GPU se houver. |
| `eval_datasets.py` | Compara modelos nos dez conjuntos originais (e opcionalmente numa pasta do TJMA). |
| `export_onnx.py` | Exporta para ONNX (e int8), confere contra o PyTorch. |

Todos esperam ser rodados da raiz do repositório e gravam em `notebooks/`
(ignorado pelo git).

## Receita do modelo publicado

```bash
# 1. dados (cerca de 3 horas a 5 s por pedido)
python scripts/tjma/oracle.py collect --n 1100 --sleep 5 --verify-every 100

# 2. treino (RTX 3080: cerca de 5 minutos; 200 imagens separadas antes em
#    notebooks/data/tjma_dev para o desenvolvimento)
python scripts/tjma/train.py --init notebooks/txtcaptcha_unified.pt \
    --aug-data notebooks/data/tjma:1 \
    --steps 10000 --lr 5e-4 --num-workers 8 --out notebooks/txtcaptcha_tjma.pt

# 3. medida no servidor, em captchas novos
python scripts/tjma/oracle.py eval --model notebooks/txtcaptcha_tjma.pt \
    --n 200 --sleep 5 --out notebooks/data/tjma_eval
```

## Resultado

| Modelo | Desenvolvimento (200, offline) | Servidor (200 captchas novos) |
|---|---|---|
| `jtrecenti/txtcaptcha-crnn` v0.1.0 (`mask`, `length=5`) | 0% (0 de 110) | 0 de 9 (teste anterior) |
| `txtcaptcha_tjma.pt` | 98,5% | **93,0% (186 de 200)** |

A medição no servidor foi em 22/12/2026, das 17:54 às 18:29, com 400
pedidos espaçados em 5 s e nenhum bloqueio. As mesmas 200 imagens, lidas
offline com a resposta do JWT, dão os mesmos 93,0%, e os outros candidatos
treinados ficam entre 91% e 93,5% nelas: a amostra nova é mais difícil que
o conjunto de desenvolvimento. Os erros são trocas de um caractere
(`0`/`6`/`8`, `a`/`d`, `e`/`6`). Como o servidor recusa a resposta errada
sem custo além de um novo captcha, vale tentar de novo (com 93% por
tentativa, duas falhas seguidas acontecem em cerca de 0,5% dos casos).

## Por que um modelo separado

Misturar o TJMA com o corpus original (para manter um modelo só) chegou a
97% no TJMA, mas piorou de forma instável alguns conjuntos antigos cujo
texto encosta na borda da imagem (cadesp, tjmg, sei): o modelo passa a
largar o último caractere, e o efeito muda de uma execução para outra. Sem
aumento de dados os conjuntos antigos ficam intactos, mas o TJMA cai para
cerca de 82%. O ajuste só com o TJMA foi o melhor no TJMA (98,5% no
desenvolvimento, contra 95,5% com o corpus original misturado, ambos com
1.946 imagens). Por isso o TJMA tem um checkpoint próprio e o modelo
unificado não muda.
