#!/usr/bin/env python3
"""
Pipeline OCR + Visao LLM -> JSON estruturado.

Etapas:
  1. PRE-PROCESSAMENTO  (OpenCV)  -> paginas limpas em PNG
  2. OCR                (Tesseract)-> texto por pagina (apoio)
  3. VISAO LLM          (OpenRouter)-> JSON por pagina, usando imagem + texto OCR
  4. MESCLA + VALIDACAO -> JSON final conforme o schema

Uso:
    python pipeline.py Matricula-2.476.pdf -o saida
    python pipeline.py Matricula-2.476.pdf -o saida --model google/gemma-4-26b-a4b-it:free
    python pipeline.py doc.pdf -o saida --schema meu_schema.json --no-ocr

Credenciais: lidas de .env (OPENROUTER_API_KEY).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent
DEFAULT_SCHEMA = ROOT / "schema_matricula.json"


# --------------------------------------------------------------------------- #
# Configuracao / ambiente
# --------------------------------------------------------------------------- #
def load_env(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def find_tesseract() -> tuple[str | None, str | None, str | None]:
    """Retorna (binario, tessdata, libdir) ou (None, None, None)."""
    candidates = []
    if os.getenv("TESSERACT_BIN"):
        candidates.append(Path(os.environ["TESSERACT_BIN"]))
    candidates.append(ROOT / ".tools" / "tesseract" / "usr" / "bin" / "tesseract")
    which = shutil.which("tesseract")
    if which:
        candidates.append(Path(which))

    for binary in candidates:
        if not binary.exists():
            continue
        prefix = binary.parent.parent  # <prefix>/usr/bin/tesseract
        tessdata = prefix / "share" / "tesseract-ocr"
        if tessdata.exists():
            tessdata = next(tessdata.glob("*/tessdata"), tessdata)
        else:
            tessdata = None
        libs = sorted((prefix / "lib").glob("*linux-gnu*"))
        libdir = str(libs[0]) if libs else None
        return str(binary), (str(tessdata) if tessdata and tessdata.exists() else None), libdir
    return None, None, None


# --------------------------------------------------------------------------- #
# 1. Pre-processamento
# --------------------------------------------------------------------------- #
def preprocess_pdf(pdf: Path, outdir: Path, dpi: int, force: bool, rotate: str = "auto") -> list[Path]:
    pages = sorted(outdir.glob("page-*-clean.png"))
    if pages and not force:
        return pages

    outdir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "preprocess_scan.py"), str(pdf),
           "-o", str(outdir), "--dpi", str(dpi), "--rotate", rotate]
    subprocess.run(cmd, check=True)
    pages = sorted(outdir.glob("page-*-clean.png"))
    if not pages:
        sys.exit("pre-processamento nao gerou paginas")
    return pages


# --------------------------------------------------------------------------- #
# 2. OCR
# --------------------------------------------------------------------------- #
def tsv_to_text(tsv: str) -> str:
    """Reconstroi o texto preservando linhas/paragrafos a partir do TSV do Tesseract."""
    rows = []
    for raw in tsv.splitlines()[1:]:
        p = raw.split("\t")
        if len(p) < 12 or not p[11].strip():
            continue
        try:
            conf = float(p[10])
        except ValueError:
            continue
        rows.append((int(p[1]), int(p[2]), int(p[3]), int(p[4]), int(p[5]), conf, p[11]))
    if not rows:
        return ""
    rows.sort()
    out, last = [], None
    for page, block, par, line, word, conf, text in rows:
        key = (page, block, par, line)
        if last is not None:
            if (page, block, par) != (last[0], last[1], last[2]):
                out.append("\n\n")
            elif line != last[3]:
                out.append("\n")
            else:
                out.append(" ")
        out.append(text)
        last = key
    return "".join(out).strip()


def ocr_page(
    png: Path, outdir: Path, lang: str, force: bool,
    engine: str = "tesseract", threads: int = 1,
) -> str:
    outdir.mkdir(parents=True, exist_ok=True)
    txt = outdir / (png.stem + ".txt")
    if txt.exists() and not force:
        return txt.read_text(encoding="utf-8")

    if engine == "rapidocr":
        os.environ["OMP_NUM_THREADS"] = str(threads)
        from rapidocr_onnxruntime import RapidOCR

        result, _ = RapidOCR()(str(png))
        text = "\n".join(item[1] for item in (result or []))
        txt.write_text(text, encoding="utf-8")
        return text

    binary, tessdata, libdir = find_tesseract()
    if not binary:
        print("  aviso: tesseract nao encontrado; seguindo so com visao")
        return ""

    env = os.environ.copy()
    if tessdata:
        env["TESSDATA_PREFIX"] = tessdata
    if libdir:
        env["LD_LIBRARY_PATH"] = libdir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["OMP_THREAD_LIMIT"] = str(max(1, threads))

    base = outdir / png.stem
    subprocess.run(
        [binary, str(png), str(base), "-l", lang, "--psm", "3", "tsv"],
        env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    tsv_path = Path(str(base) + ".tsv")
    text = tsv_to_text(tsv_path.read_text(encoding="utf-8")) if tsv_path.exists() else ""
    txt.write_text(text, encoding="utf-8")
    return text


# --------------------------------------------------------------------------- #
# 3. Visao LLM
# --------------------------------------------------------------------------- #
def encode_image(png: Path, width: int, quality: int = 85) -> str:
    im = Image.open(png).convert("L")
    if im.width > width:
        im = im.resize((width, int(im.height * width / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


PROMPT = """Voce extrai dados de documentos imobiliarios brasileiros (matriculas).

Voce recebe:
1) A IMAGEM de uma pagina do documento.
2) O TEXTO OCR dessa mesma pagina (Tesseract), que pode conter erros.

Use a imagem como fonte de verdade (principalmente para numeros, nomes, CPF, valores e datas).
Use o OCR como apoio para nao omitir trechos.

Preencha o JSON conforme este JSON Schema:
{schema}

Regras:
- Responda SOMENTE com o objeto JSON. Sem markdown, sem comentarios.
- Nao invente. Campo ausente = null; lista ausente = [].
- Copie numeros exatamente como aparecem.
- Datas: se o ano estiver abreviado (ex.: 07.02.83), o seculo nao estiver escrito ou houver
  qualquer duvida, copie o texto literal em "data_texto" e deixe "data" como null.
  So preencha "data" (AAAA-MM-DD) quando o seculo estiver explicito ou inequivoco.
- Valores monetarios: numero decimal (ex.: 150000.00), sem "R$" e sem separador de milhar.
- CPF/CNPJ/RG/registros: mantenha a formatacao original do documento.
- "pagina" sempre igual a {page}.
- "proprietarios": titulares atuais (nao inclua quem apenas vendeu no passado).
- "atos": cada averbacao/registro encontrado, inclusive os que continuam da pagina anterior.
- "onus_e_gravames": hipoteca, penhora, alienacao fiduciaria, usufruto, indisponibilidade etc.
- Se a pagina nao tiver algum bloco, deixe o bloco com campos null / listas vazias.

Transcricao OCR (apoio, pode conter erros):
\"\"\"
{ocr}
\"\"\"

Pagina {page} de {total}.
"""


class OpenRouter:
    def __init__(
        self, model: str, api_key: str, reasoning: bool,
        retries: int = 4, timeout: int = 120,
    ):
        self.model = model
        self.api_key = api_key
        self.reasoning = reasoning
        self.retries = retries
        self.timeout = timeout
        self.cost = 0.0
        self.tokens = 0

    def chat(self, content: list[dict], temperature: float = 0.1,
             reasoning: bool | None = None) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": temperature,
        }
        if reasoning if reasoning is not None else self.reasoning:
            body["reasoning"] = {"enabled": True}
        body["provider"] = {"sort": "latency", "allow_fallbacks": True}

        last_err = ""
        for attempt in range(self.retries):
            try:
                r = requests.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                        "X-Title": "ocr-pipeline",
                    },
                    data=json.dumps(body),
                    timeout=(10, self.timeout),
                )
            except requests.exceptions.Timeout:
                last_err = f"timeout de {self.timeout}s"
                print(f"  {last_err}; tentando de novo")
                time.sleep(3)
                continue
            except requests.RequestException as exc:
                last_err = str(exc)
                time.sleep(5 * (attempt + 1))
                continue

            if r.status_code == 200:
                data = r.json()
                usage = data.get("usage") or {}
                self.cost += float(usage.get("cost") or 0)
                self.tokens += int(usage.get("total_tokens") or 0)
                msg = data["choices"][0]["message"]
                text = (msg.get("content") or "").strip()
                if text:
                    return text
                last_err = "resposta vazia"
            else:
                try:
                    last_err = r.json().get("error", {}).get("message", r.text)
                except ValueError:
                    last_err = r.text
                if r.status_code in (429, 500, 502, 503, 504):
                    wait = 8 * (attempt + 1)
                    print(f"  HTTP {r.status_code}: aguardando {wait}s ({last_err[:60]})")
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"HTTP {r.status_code}: {last_err}")

        raise RuntimeError(f"falha apos {self.retries} tentativas: {last_err}")


def parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    raise ValueError("resposta nao contem JSON valido")


REGISTRO_KEYS = {"comarca", "uf", "oficio", "matricula", "livro", "folha", "cnm", "data_abertura"}


def _normalize_fragment(data) -> dict:
    """Garante os blocos do schema, mesmo quando o modelo achata o JSON."""
    if not isinstance(data, dict):
        return {}
    if not isinstance(data.get("registro"), dict):
        flat = {k: data.pop(k) for k in list(data) if k in REGISTRO_KEYS}
        if flat:
            data["registro"] = flat
    for bloco in ("registro", "imovel", "confrontacoes"):
        if not isinstance(data.get(bloco), dict):
            data[bloco] = {}
    for bloco in ("proprietarios", "atos", "onus_e_gravames", "observacoes"):
        if not isinstance(data.get(bloco), list):
            data[bloco] = []
    if not isinstance(data["imovel"].get("confrontacoes"), dict):
        data["imovel"]["confrontacoes"] = {}
    return data


def _has_content(bloco) -> bool:
    if isinstance(bloco, dict):
        return any(v not in (None, "", {}, []) for v in bloco.values() if v != {})
    if isinstance(bloco, list):
        return len(bloco) > 0
    return bool(bloco)


def _fragment_ok(data: dict) -> bool:
    if not data:
        return False
    if not isinstance(data.get("registro"), dict) or not isinstance(data.get("imovel"), dict):
        return False
    if not isinstance(data.get("proprietarios"), list) or not isinstance(data.get("atos"), list):
        return False
    # uma matricula sempre tem dados de registro e do imovel
    return _has_content(data["registro"]) and _has_content(data["imovel"])


def _merge_fragment(base: dict, extra: dict) -> dict:
    """Completa apenas o que estiver vazio em `base`."""
    if not isinstance(extra, dict):
        return base
    for chave, valor in extra.items():
        atual = base.get(chave)
        if valor in (None, {}, [], ""):
            continue
        if isinstance(atual, dict) and isinstance(valor, dict):
            base[chave] = _merge_fragment(atual, valor)
        elif isinstance(atual, list) and isinstance(valor, list):
            base[chave] = atual + [v for v in valor if v not in atual]
        elif atual in (None, {}, [], ""):
            base[chave] = valor
    return base


def vision_extract(
    png: Path, ocr_text: str, schema: dict, page: int, total: int,
    client: OpenRouter, image_width: int, force: bool, cache: Path,
    fallback: OpenRouter | None = None,
) -> dict:
    if cache.exists() and not force:
        return json.loads(cache.read_text(encoding="utf-8"))

    prompt = PROMPT.format(
        schema=json.dumps(schema, ensure_ascii=False),
        ocr=ocr_text[:20000] if ocr_text else "(sem OCR)",
        page=page,
        total=total,
    )
    image_b64 = encode_image(png, image_width)
    content = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
    ]

    def pedir(cli: OpenRouter, extra: str = "", temp: float = 0.1) -> dict:
        msgs = list(content)
        if extra:
            msgs.append({"type": "text", "text": extra})
        return _normalize_fragment(parse_json(cli.chat(msgs, temperature=temp)))

    data = pedir(client)
    if not _fragment_ok(data):
        print(" [incompleto; pedindo correcao]", end="")
        correcao = pedir(
            client,
            "Sua resposta anterior veio incompleta ou com blocos nulos. "
            "Responda com o JSON COMPLETO (registro, imovel, proprietarios, atos), sem markdown.",
            temp=0.0,
        )
        data = _merge_fragment(data, correcao)

    if not _fragment_ok(data) and fallback is not None:
        print(f" [fallback {fallback.model}]", end="")
        data = pedir(fallback)

    if not _fragment_ok(data):
        raise RuntimeError("extracao estruturalmente invalida")

    data["_pagina"] = page
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


# --------------------------------------------------------------------------- #
# 4. Mescla / validacao
# --------------------------------------------------------------------------- #
def merge_value(a, b):
    if a is None:
        return b
    if b is None:
        return a
    if isinstance(a, dict) and isinstance(b, dict):
        out = dict(a)
        for key, value in b.items():
            out[key] = merge_value(out.get(key), value)
        return out
    if isinstance(a, list) and isinstance(b, list):
        return a + b
    if a == b:
        return a
    if isinstance(a, str) and a.strip().lower() in ("", "nao_identificado", "não identificado", "desconhecido", "n/a"):
        return b
    return a


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).strip().upper()


def _merge_dups(items: list[dict], key_fn) -> list[dict]:
    out: dict[str, dict] = {}
    for item in items:
        key = key_fn(item)
        if key and key in out:
            merged = merge_value(out[key], item)
            pgs = sorted({p for p in (out[key].get("pagina"), item.get("pagina")) if p})
            if pgs:
                merged["pagina"] = pgs[0]
                if len(pgs) > 1:
                    merged["paginas"] = pgs
            out[key] = merged
        else:
            out[key or f"__{len(out)}"] = item
    return list(out.values())


def _ato_key(ato: dict) -> str | None:
    tipo = ato.get("tipo") or ""
    m = re.match(r"\s*([A-Za-z]+)\s*[-–]?\s*(\d+)", tipo)
    ano = (ato.get("data") or ato.get("data_texto") or "")[-2:]
    if m:
        return f"{m.group(1).upper()}-{int(m.group(2))}-{ano}"
    return _norm(tipo) + "|" + _norm((ato.get("descricao") or "")[:60])


def _derive_area(doc: dict) -> None:
    im = doc.get("imovel") or {}
    if im.get("area_ha"):
        return
    texto = im.get("area_texto") or ""
    m = re.search(r"(\d{1,3}(?:\.\d{3})*(?:,\d+)?)\s*m(?:2|²)", texto.replace(" ", ""))
    if m:
        try:
            im["area_ha"] = round(float(m.group(1).replace(".", "").replace(",", ".")) / 10000, 4)
            return
        except ValueError:
            pass
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:ha|hectares)", texto, re.IGNORECASE)
    if m:
        try:
            im["area_ha"] = round(float(m.group(1).replace(".", "").replace(",", ".")), 4)
        except ValueError:
            pass


_GARANTIA = ("hipotec", "cedula", "cédula", "penhor", "garantia",
             "indisponibilidade", "arresto", "sequestro")


_TRANSFERENCIA = ("venda", "compra", "transmiss", "doacao", "doação", "permuta",
                  "arremat", "adjudic", "partilha", "aquisic", "usucapiao")


def _is_transfer(ato: dict) -> bool:
    """Ato que transfere dominio: tem adquirentes e nao e garantia/onus."""
    if not ato.get("adquirentes"):
        return False
    tipo = (ato.get("tipo") or "")
    desc = _norm(ato.get("descricao") or "").lower()
    if any(k in desc for k in _GARANTIA):
        return False
    if re.match(r"^(R|REG)", _norm(tipo)):
        return True
    return any(k in _norm(tipo + " " + desc).lower() for k in _TRANSFERENCIA)


MESES = {"janeiro": 1, "fevereiro": 2, "marco": 3, "abril": 4, "maio": 5,
         "junho": 6, "julho": 7, "agosto": 8, "setembro": 9, "outubro": 10,
         "novembro": 11, "dezembro": 12}


def _ato_date_key(ato: dict) -> str:
    """Data comparavel (AAAA-MM-DD), aceitando ISO, dd.mm.aa ou "24 de agosto de 1.981"."""
    data = str(ato.get("data") or "")
    if re.match(r"^\d{4}-\d{2}-\d{2}", data):
        return data[:10]
    texto = str(ato.get("data_texto") or "")
    m = re.match(r"(\d{1,2})[./-](\d{1,2})[./-](\d{2,4})", texto)
    if m:
        dia, mes, ano = m.groups()
        ano = int(ano)
        if ano < 100:
            ano = 1900 + ano if ano > 40 else 2000 + ano
        return f"{ano:04d}-{int(mes):02d}-{int(dia):02d}"
    m = re.search(r"(\d{1,2})\s+de\s+([a-zç]+)\s+de\s+([\d.]+)", texto, re.IGNORECASE)
    if m:
        dia, nome_mes, ano = m.groups()
        mes = MESES.get(_norm(nome_mes).lower())
        if mes:
            return f"{int(ano.replace('.', '')):04d}-{mes:02d}-{int(dia):02d}"
    return "9999"


def _derive_current_owners(doc: dict) -> None:
    """Titular atual = adquirentes do ultimo ato de transmissao."""
    atos = doc.get("atos") or []
    transfers = [a for a in atos if _is_transfer(a)]
    if not transfers:
        doc["titularidade_atual"] = {
            "proprietarios": [], "baseado_em": {}, "metodo": "sem ato de transmissao identificado",
        }
        return
    transfers.sort(key=lambda a: (_ato_date_key(a), a.get("pagina") or 0))
    last = transfers[-1]
    atuais, vistos = [], set()
    por_nome = {_norm(p.get("nome", "")): p for p in doc.get("proprietarios") or []}
    for nome in last.get("adquirentes") or []:
        chave = _norm(nome)
        if not chave or chave in vistos:
            continue
        vistos.add(chave)
        atuais.append(por_nome.get(chave) or {"nome": nome})
    doc["titularidade_atual"] = {
        "proprietarios": atuais,
        "baseado_em": {
            "tipo": last.get("tipo"),
            "data": last.get("data") or last.get("data_texto"),
            "pagina": last.get("pagina"),
        },
        "metodo": "adquirentes do ultimo registro de transmissao (exclui garantias/onus)",
    }


def merge_pages(fragments: list[dict]) -> dict:
    doc: dict = {}
    for frag in fragments:
        doc = merge_value(doc, {k: v for k, v in frag.items() if not k.startswith("_")})

    doc["proprietarios"] = _merge_dups(
        doc.get("proprietarios") or [],
        lambda x: _norm(x.get("nome", "")) or None,
    )
    doc["atos"] = _merge_dups(
        doc.get("atos") or [],
        _ato_key,
    )
    # data com seculo inventado nao sobrevive: confere com o literal impresso
    for ato in doc.get("atos") or []:
        data, texto = ato.get("data"), (ato.get("data_texto") or "").strip()
        m = re.search(r"(\d{2})[./-](\d{2})[./-](\d{2})$", texto)
        if data and m and int(str(data)[:4]) % 100 != int(m.group(3)):
            ato["data"] = None

    doc["onus_e_gravames"] = _merge_dups(
        doc.get("onus_e_gravames") or [],
        lambda x: _norm(x.get("tipo", "")) + "|" + _norm((x.get("descricao") or "")[:50]),
    )

    _derive_area(doc)
    _derive_current_owners(doc)

    seen, obs = set(), []
    for item in doc.get("observacoes") or []:
        k = _norm(item)
        if k and k not in seen:
            seen.add(k)
            obs.append(item)
    doc["observacoes"] = obs
    return doc


def validate(doc: dict, schema: dict) -> list[str]:
    try:
        import jsonschema
    except ImportError:
        return ["jsonschema nao instalado (validacao ignorada)"]
    validator = jsonschema.Draft7Validator(schema)
    return [
        f"{'/'.join(str(p) for p in e.path) or '<raiz>'}: {e.message}"
        for e in sorted(validator.iter_errors(doc), key=lambda e: list(e.path))
    ]


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="OCR + visao LLM -> JSON estruturado.")
    ap.add_argument("pdf")
    ap.add_argument("-o", "--outdir", default="saida")
    ap.add_argument("--schema", default=str(DEFAULT_SCHEMA))
    ap.add_argument("--model", default="google/gemma-4-26b-a4b-it")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--rotate", default="auto", choices=["auto", "0", "90", "180", "270"],
                    help="orientacao das paginas (auto = OSD do Tesseract)")
    ap.add_argument("--image-width", type=int, default=1500)
    ap.add_argument("--lang", default="por")
    ap.add_argument("--ocr-engine", default="tesseract", choices=["tesseract", "rapidocr"])
    ap.add_argument("--ocr-threads", type=int, default=1,
                    help="threads do OCR (1 = um nucleo; Tesseract usa OMP_THREAD_LIMIT)")
    ap.add_argument("--no-ocr", action="store_true")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--fallback-model", default="google/gemini-2.5-flash-lite",
                    help="modelo usado se o principal devolver JSON invalido ('' desliga)")
    ap.add_argument("--reasoning", action="store_true",
                    help="liga o raciocinio do modelo (mais lento; off por padrao)")
    ap.add_argument("--timeout", type=int, default=120, help="timeout por chamada (s)")
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="ignora cache")
    ap.add_argument("--strict", action="store_true", help="falha se o JSON nao validar")
    args = ap.parse_args()

    load_env()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key and not args.no_vision:
        sys.exit("OPENROUTER_API_KEY ausente no .env")

    pdf = Path(args.pdf)
    if not pdf.exists():
        sys.exit(f"arquivo nao encontrado: {pdf}")
    outdir = Path(args.outdir)
    pages_dir = outdir / "paginas"
    ocr_dir = outdir / "ocr"
    frag_dir = outdir / "fragmentos"
    schema = json.loads(Path(args.schema).read_text(encoding="utf-8"))

    print(f"[1/4] pre-processando {pdf.name}")
    pages = preprocess_pdf(pdf, pages_dir, args.dpi, args.force, args.rotate)
    print(f"      {len(pages)} pagina(s)")

    print("[2/4] OCR")
    texts = []
    for i, png in enumerate(pages, 1):
        text = "" if args.no_ocr else ocr_page(
            png, ocr_dir, args.lang, args.force, args.ocr_engine, args.ocr_threads
        )
        texts.append(text)
        print(f"      pag {i}: {len(text)} chars")

    client = OpenRouter(args.model, api_key or "", args.reasoning,
                        retries=args.retries, timeout=args.timeout)
    fallback = (
        OpenRouter(args.fallback_model, api_key or "", False,
                   retries=args.retries, timeout=args.timeout)
        if args.fallback_model else None
    )
    fragments = []
    failures = []
    if not args.no_vision:
        print(f"[3/4] visao LLM ({args.model})")
        for i, png in enumerate(pages, 1):
            print(f"      pag {i}/{len(pages)}...", end="", flush=True)
            t0 = time.time()
            try:
                frag = vision_extract(
                    png, texts[i - 1], schema, i, len(pages),
                    client, args.image_width, args.force, frag_dir / f"pag-{i}.json",
                )
            except Exception as exc:  # continua nas outras paginas
                print(f" falhou ({time.time() - t0:.0f}s): {exc}")
                failures.append(i)
                continue
            fragments.append(frag)
            print(f" ok ({time.time() - t0:.0f}s)")

    if args.no_vision:
        out = outdir / (pdf.stem + ".ocr.txt")
        out.write_text("\n\n".join(texts), encoding="utf-8")
        print(f"texto OCR: {out}")
        return

    if not fragments:
        sys.exit("nenhuma pagina processada pela visao")
    if failures:
        print(f"  aviso: paginas sem extracao: {failures}")

    print("[4/4] mesclando e validando")
    doc = merge_pages(fragments)
    errors = validate(doc, schema)
    doc["_meta"] = {
        "arquivo": pdf.name,
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "modelo": args.model,
        "paginas": len(pages),
        "tokens": client.tokens,
        "custo_usd": round(client.cost, 6),
    }

    result = outdir / (pdf.stem + ".json")
    result.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

    for err in errors:
        print("  schema:", err)
    print(f"JSON: {result}")
    print(f"custo: US$ {client.cost:.4f} | tokens: {client.tokens}")
    if errors and args.strict:
        sys.exit(1)


if __name__ == "__main__":
    main()
