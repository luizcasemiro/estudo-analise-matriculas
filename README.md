# Pipeline OCR + Visão LLM → JSON

Extrai informação estruturada de PDFs digitalizados (matrículas, contratos,
documentos escaneados) combinando **pré-processamento com OpenCV**, **OCR
Tesseract** e **visão de um LLM** via OpenRouter.

## Arquitetura

```
PDF
 └─[1] preprocess_scan.py (OpenCV)
      deskew · corte de bordas · flatten de fundo · CLAHE · unsharp
      → paginas/page-N-clean.png
 └─[2] Tesseract (por)
      → ocr/page-N.txt            (texto de apoio, com erros)
 └─[3] Visão LLM (OpenRouter)
      imagem + texto OCR + JSON Schema
      → fragmentos/pag-N.json     (JSON por página)
 └─[4] mescla + validação
      → <documento>.json
```

Por que os dois juntos: o OCR acerta a maior parte do texto corrido e dá
"âncora" para números; o modelo de visão corrige o que o OCR erra e lê o que
o OCR perde (carimbos, manuscritos, tabelas).

## Uso

```bash
cd /home/luiz/ocr
.venv/bin/python pipeline.py Matricula-2.476.pdf -o saida
```

Saída:

- `saida/<nome>.json` — JSON final validado contra o schema
- `saida/paginas/` — páginas limpas (cache)
- `saida/ocr/` — texto do Tesseract por página
- `saida/fragmentos/` — JSON bruto de cada página (cache)

Opções úteis:

| Opção | Efeito |
|---|---|
| `--model` | modelo OpenRouter (padrão `google/gemma-4-26b-a4b-it`) |
| `--schema` | outro JSON Schema (padrão `schema_matricula.json`) |
| `--no-ocr` | só visão |
| `--no-vision` | só OCR (gera `.ocr.txt`) |
| `--no-reasoning` | desliga o raciocínio do modelo (mais rápido/barato) |
| `--image-width` | largura da imagem enviada (padrão 1500 px) |
| `--rotate` | `auto` (detecta 90/180/270 via OSD) ou força `0/90/180/270` |
| `--timeout` | timeout por chamada em segundos (padrão 120) |
| `--force` | ignora o cache e refaz tudo |
| `--strict` | falha se o JSON não validar |

## Exportar uma pasta completa

```bash
.venv/bin/python exportar.py pdf/9918.pdf -o resultado/9918
```

Gera:

```
resultado/9918/
  9918.pdf              original
  9918-limpo.pdf        sem camadas coloridas (pikepdf)
  paginas/              renders 300 dpi
  texto/                OCR por pagina + consolidado
  json/9918.json        dados estruturados
  json/fragmentos/      JSON bruto por pagina
  analise/analise.md    analise redigida pelo modelo
```

PDFs do ONR/registradores costumam ter o scan em cinza (`DeviceGray`) e as
tarjas/marcas d'agua em XObjects RGB com alpha. O `strip_color_layers.py`
remove so esses XObjects, sem tocar no texto — o que tambem melhora o OCR.

## Relatório de revisão (HTML)

Cada exportação gera `relatorio.html`: página renderizada com as **caixas de
evidência** de cada campo (verde = exato, âmbar = fuzzy, azul = derivado),
tabela lateral clicável e a lista de alertas. Autocontido (imagens embutidas).

```bash
python relatorio.py resultado/9918        # ou -o revisao.html
```

### Recortes de dúvida

Toda linha de evidência com `fuzzy`, `conf_ocr < 65` ou divergência gera um
recorte ampliado em `crops/` (PNG 2×), com `crops/manifest.json`
(campo, página, bbox, confianças, valor). O `relatorio.html` mostra esses
recortes na seção "Recortes de dúvida" — o revisor vê exatamente o trecho.

## Grounding e validação (anti-alucinação)

Todo valor extraído é ancorado no OCR (TSV do Tesseract):

- `exato` / `fuzzy` — tolera acentos, pontuação e quebra de linha (janelas de 2–3 linhas)
- campo crítico **sem âncora vira `null`** e entra em `_alertas`
- `re-OCR localizado`: crop da linha (±25%), 2× e `psm 7` para confirmar fuzzy
- checagens de domínio: CPF/CNPJ (mod-11), datas, cadeia dominial, área/alqueires, numeração

O JSON final ganha:

- `_evidencias`: caminho do campo → `match`, `pagina`, `bbox`, `conf_ocr`, `reocr`
- `_alertas`: `nao_ancorado`, `cpf_invalido`, `cadeia_dominial_quebrada`,
  `numeracao_repetida`, `area_divergente`, `reocr_divergente`...

Schema validation continua, mas **não** substitui o grounding: um CPF inventado
passa no schema. `--no-analysis` pula só a análise final.

## Referências

Levantamento de técnicas de OCR híbrido e anti-alucinação:
[`docs/referencias.md`](docs/referencias.md).

## Interface web

```bash
./web/run.sh                 # http://127.0.0.1:8000
```

- upload de PDF, progresso por etapa e log ao vivo
- abas: resumo, JSON, análise, recortes de dúvida e arquivos
- jobs persistidos em `web/jobs/` (histórico)
- autenticação HTTP Basic (`WEB_USER` / `WEB_PASS` no `.env`)

Exposição via Cloudflare Tunnel:

```bash
.tools/cloudflared tunnel login                    # uma vez (navegador)
./web/setup_tunnel.sh pdf-extrator pdf.luizcasemiro.com.br
.tools/cloudflared tunnel run pdf-extrator
```

## Medições

Cada exportação grava `medicoes/`:

- `benchmark.md` — tabela por etapa (tempo, CPU self/filhos, CPU %, RAM pico)
- `benchmark.json` — dados completos + ambiente (CPUs, RAM, OpenCL/CUDA)
- `samples.csv` — amostras de RAM/CPU a cada 50 ms

Execução é **100% CPU**: OpenCV sem CUDA e com OpenCL desligado
(`cv2.ocl.setUseOpenCL(False)`), sem torch/onnxruntime; o LLM roda no
OpenRouter (servidor remoto).

## OCR: Tesseract (padrão) ou RapidOCR

```bash
--ocr-engine tesseract   # padrão
--ocr-engine rapidocr    # experimental (precisa de requirements-ocr-rapid.txt)
--ocr-threads 1          # padrão: 1 núcleo (OMP_THREAD_LIMIT)
```

Medido na página 1 (300 dpi):

| Engine | Tempo | CPU (user+sys) | RAM | Português |
|---|---|---|---|---|
| Tesseract 4 threads | 2,6 s | 5,1 s | 70 MB | bom |
| Tesseract 1 thread | 2,9 s | 2,8 s | 70 MB | bom |
| RapidOCR 4 threads | 11–13 s | 38 s | 560 MB | sem acentos |
| RapidOCR 1 thread | 12,7 s | 38 s | 559 MB | sem acentos |

O Tesseract com 1 thread perde ~10% de tempo e economiza ~45% de CPU.
RapidOCR usa o modelo chinês/inglês por padrão (sem acentos) e o
onnxruntime não respeita `OMP_NUM_THREADS`; para português seria preciso
um modelo latino. Por isso o padrão continua Tesseract.

## Custo

No teste com 3 páginas: ~12k tokens e **US$ 0,003 por página**
(~US$ 0,01 o documento) no modelo pago. A variante `:free` existe, mas o
pool gratuito costuma retornar 429 — o pipeline reenvia com backoff.

## Schema

`schema_matricula.json` cobre matrícula de imóvel: registro, imóvel
(área, INCRA/NIRF/CAR/CCIR, confrontações), proprietários, atos
(averbações/registros) e ônus. Para outro tipo de documento, crie outro
schema e rode com `--schema`.

## Dependências

- Python: `requirements.txt` (OpenCV, Pillow, requests, jsonschema)
- `pdftoppm` (poppler-utils)
- Tesseract + `por.traineddata`: o pipeline procura em `.tools/tesseract/`
  (portátil, sem precisar de root), depois em `TESSERACT_BIN` e no `PATH`.

## Limitações

- Páginas viradas são detectadas pelo OSD do Tesseract (0/90/180/270); se o
  OSD falhar ou tiver confiança baixa, force com `--rotate 90`.
- A resolução real das imagens do PDF limita o OCR (aqui ~200–244 dpi).
- O JSON final herda eventuais erros de leitura; `_meta` registra modelo e custo.
