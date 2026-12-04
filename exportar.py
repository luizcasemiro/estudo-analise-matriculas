#!/usr/bin/env python3
"""
Exporta um PDF de matricula em uma pasta organizada, medindo tempo/CPU/RAM
de cada etapa.

    <saida>/
      <nome>.pdf              PDF original
      <nome>-limpo.pdf        PDF sem camadas coloridas (quando existirem)
      paginas/                renders usados no pipeline
      texto/                  OCR por pagina + texto consolidado
      json/<nome>.json        dados estruturados (schema)
      json/fragmentos/        JSON bruto de cada pagina
      analise/analise.md      analise do documento escrita pelo modelo
      medicoes/               benchmark.md, benchmark.json, samples.csv

Uso:
    python exportar.py pdf/9918.pdf -o resultado/9918
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import pikepdf

from pipeline import (
    DEFAULT_SCHEMA, OpenRouter, load_env, merge_pages, ocr_page,
    preprocess_pdf, validate, vision_extract,
)
from checks import run_checks
from grounding import apply_grounding, build_index, reocr_confirm
from prof import Profiler
from strip_color_layers import color_image_names, strip_page

ROOT = Path(__file__).resolve().parent

ANALISE_PROMPT = """Voce e um analista documental de registros de imoveis.

Recebe o JSON estruturado de uma matricula (extraido por visao + OCR) e o texto OCR.
Escreva uma analise em Markdown, em portugues, com estas secoes:

1. Resumo do documento (tipo, cartorio, matricula, data)
2. Imovel (area, localizacao, confrontacoes)
3. Titulares e cadeia dominial (atos em ordem cronologica)
4. Onus, gravames e restricoes
5. Pontos de atencao e inconsistencias (marque inferencias como "possivel")
6. Dados ausentes ou ilegiveis

Regras:
- Use os numeros, nomes e datas exatamente como estao no JSON.
- Nao invente; se algo nao estiver no JSON, diga que nao consta.
- Considere "_alertas" (campos nao ancorados no OCR, CPF invalido, cadeia quebrada,
  divergencia de area): trate como pendencias e nao invente dados para preenche-las.
- "titularidade_atual" (quando existir) e o titular ATUAL, derivado do ultimo ato de
  transmissao. "proprietarios" e a lista historica de todos os titulares citados:
  nao trate todos como proprietarios atuais.
- Seja objetivo e curto; use listas e tabelas quando ajudar.
- Nao repita o JSON inteiro.

JSON:
{json}

Texto OCR (apoio, pode conter erros):
\"\"\"
{ocr}
\"\"\"
"""


def clean_layers(src: Path, dest: Path) -> int:
    pdf = pikepdf.open(src)
    total = 0
    for page in pdf.pages:
        total += strip_page(pdf, page, color_image_names(page))
    if total:
        pdf.save(dest)
    pdf.close()
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description="Exporta PDF -> pasta com OCR, JSON, analise e medicoes.")
    ap.add_argument("pdf")
    ap.add_argument("-o", "--outdir", default=None)
    ap.add_argument("--name", default=None, help="nome base dos arquivos (padrao: nome do PDF)")
    ap.add_argument("--model", default="google/gemma-4-26b-a4b-it")
    ap.add_argument("--fallback-model", default="",
                    help="desligado por padrao (ex.: google/gemini-2.5-flash-lite)")
    ap.add_argument("--schema", default=str(DEFAULT_SCHEMA))
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--image-width", type=int, default=1500)
    ap.add_argument("--rotate", default="auto", choices=["auto", "0", "90", "180", "270"])
    ap.add_argument("--lang", default="por")
    ap.add_argument("--ocr-engine", default="tesseract", choices=["tesseract", "rapidocr"])
    ap.add_argument("--ocr-threads", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--max-pages", type=int, default=0, help="limita paginas (teste)")
    ap.add_argument("--no-analysis", action="store_true")
    ap.add_argument("--no-report", action="store_true", help="nao gera relatorio.html")
    ap.add_argument("--remerge", action="store_true",
                    help="reaproveita fragmentos/OCR e refaz so o merge + analise")
    args = ap.parse_args()

    load_env()
    src = Path(args.pdf).resolve()
    if not src.exists():
        sys.exit(f"nao encontrado: {src}")
    stem = args.name or src.stem
    out = Path(args.outdir) if args.outdir else ROOT / "resultado" / stem

    dirs = {
        "paginas": out / "paginas",
        "texto": out / "texto",
        "json": out / "json",
        "frag": out / "json" / "fragmentos",
        "analise": out / "analise",
        "medicoes": out / "medicoes",
        "crops": out / "crops",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    prof = Profiler(dirs["medicoes"])
    prof.start()
    resumo: dict = {"pdf": src.name, "modelo": args.model, "dpi": args.dpi}
    exit_code = 0

    try:
        if args.remerge:
            frag_files = sorted(dirs["frag"].glob("pag-*.json"))
            if not frag_files:
                raise RuntimeError("sem fragmentos para remerge")
            fragments = [json.loads(f.read_text(encoding="utf-8")) for f in frag_files]
            texts = [
                (dirs["texto"] / f"ocr-pag-{i}.txt").read_text(encoding="utf-8")
                for i in range(1, len(frag_files) + 1)
            ]
            pages = fragments
            client = OpenRouter(args.model, os.getenv("OPENROUTER_API_KEY", ""),
                                False, retries=args.retries, timeout=args.timeout)
            fallback = None
            schema = json.loads(Path(args.schema).read_text(encoding="utf-8"))
            failures = []
            print(f"[remerge] {len(fragments)} fragmento(s)")

        if not args.remerge:
            with prof.stage("1. copia do original"):
                shutil.copy2(src, out / f"{stem}.pdf")

            with prof.stage("2. remocao de camadas coloridas"):
                limpo = out / f"{stem}-limpo.pdf"
                removed = clean_layers(src, limpo)
                if removed:
                    print(f"      {removed} camada(s) removida(s)")
                else:
                    shutil.copy2(src, limpo)
                    print("      nenhuma camada colorida; usando o original")
                resumo["camadas_removidas"] = removed

            with prof.stage("3. pre-processamento (pdftoppm + OpenCV)"):
                pages = preprocess_pdf(limpo, dirs["paginas"], args.dpi, args.force, args.rotate)
                if args.max_pages:
                    pages = pages[: args.max_pages]
                print(f"      {len(pages)} pagina(s)")
                resumo["paginas"] = len(pages)

            texts = []
            for i, png in enumerate(pages, 1):
                with prof.stage(f"4. OCR pagina {i}"):
                    text = ocr_page(
                        png, dirs["texto"], args.lang, args.force,
                        args.ocr_engine, args.ocr_threads,
                    )
                    (dirs["texto"] / f"ocr-pag-{i}.txt").write_text(text, encoding="utf-8")
                    texts.append(text)
                    print(f"      pag {i}: {len(text)} chars")

            with prof.stage("4b. consolidacao do texto"):
                for dup in dirs["texto"].glob("page-*-clean.txt"):
                    dup.unlink()
                (dirs["texto"] / f"{stem}.txt").write_text(
                    "\n\n".join(f"===== PAGINA {i} =====\n{t}" for i, t in enumerate(texts, 1)),
                    encoding="utf-8",
                )

            client = OpenRouter(args.model, os.getenv("OPENROUTER_API_KEY", ""),
                                False, retries=args.retries, timeout=args.timeout)
            fallback = None
            if args.fallback_model:
                fallback = OpenRouter(args.fallback_model, os.getenv("OPENROUTER_API_KEY", ""),
                                      False, retries=args.retries, timeout=args.timeout)

            schema = json.loads(Path(args.schema).read_text(encoding="utf-8"))
            fragments, failures = [], []
            for i, png in enumerate(pages, 1):
                with prof.stage(f"5. visao LLM pagina {i}"):
                    print(f"      pag {i}/{len(pages)}...", end="", flush=True)
                    t0 = time.time()
                    try:
                        frag = vision_extract(
                            png, texts[i - 1], schema, i, len(pages),
                            client, args.image_width, args.force, dirs["frag"] / f"pag-{i}.json",
                            fallback,
                        )
                    except Exception as exc:
                        print(f" falhou ({time.time() - t0:.0f}s): {exc}")
                        failures.append(i)
                        continue
                    fragments.append(frag)
                    print(f" ok ({time.time() - t0:.0f}s)")

        if not fragments:
            raise RuntimeError("nenhuma pagina extraida")

        with prof.stage("6. merge + validacao"):
            doc = merge_pages(fragments)
            errors = validate(doc, schema)
            anterior = {}
            json_antigo = dirs["json"] / f"{stem}.json"
            if args.remerge and json_antigo.exists():
                try:
                    anterior = json.loads(json_antigo.read_text(encoding="utf-8")).get("_meta", {})
                except ValueError:
                    anterior = {}
            doc["_meta"] = {
                "arquivo": src.name,
                "gerado_em": datetime.now().isoformat(timespec="seconds"),
                "modelo": args.model,
                "paginas": len(pages),
                "paginas_com_falha": failures,
                "tokens_extracao": anterior.get("tokens_extracao", client.tokens),
                "custo_extracao_usd": anterior.get("custo_extracao_usd", round(client.cost, 6)),
            }
            if args.remerge:
                doc["_meta"]["remerge"] = True
            for e in errors:
                print("  schema:", e)
            resumo["erros_schema"] = errors

        pngs = sorted(dirs["paginas"].glob("page-*-clean.png"),
                      key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
        with prof.stage("6b. grounding (OCR)"):
            tsvs = sorted(dirs["texto"].glob("page-*.tsv"),
                          key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
            if tsvs:
                index = build_index(tsvs)
                apply_grounding(doc, index)
                print(f"      {len(index)} linhas OCR | "
                      f"{len(doc.get('_evidencias') or {})} campos ancorados | "
                      f"{len(doc.get('_alertas') or [])} alertas")
            else:
                doc["_alertas"] = [{"campo": "_ocr", "tipo": "sem_tsv",
                                    "detalhe": "grounding ignorado (sem TSV)"}]
                print("      aviso: TSV ausente; grounding ignorado")

        with prof.stage("6c. re-OCR localizado"):
            if tsvs:
                reocr_confirm(doc, pngs, dirs["crops"])
                confirmados = sum(1 for e in (doc.get("_evidencias") or {}).values()
                                  if e.get("reocr") == "confirmado")
                print(f"      {confirmados} campo(s) confirmado(s) por crop")
                if dirs["crops"].exists():
                    print(f"      {len(list(dirs['crops'].glob('*.png')))} recorte(s) salvos em crops/")

        with prof.stage("6d. checagens de dominio"):
            doc.setdefault("_alertas", [])
            doc["_alertas"].extend(run_checks(doc))
            (dirs["json"] / f"{stem}.json").write_text(
                json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"      {len(doc['_alertas'])} alerta(s) no total")

        if not args.no_analysis:
            with prof.stage("7. analise LLM"):
                prompt = ANALISE_PROMPT.format(
                    json=json.dumps(doc, ensure_ascii=False),
                    ocr="\n\n".join(texts)[:20000],
                )
                analise = client.chat([{"type": "text", "text": prompt}], temperature=0.2,
                                      reasoning=True)
                (dirs["analise"] / "analise.md").write_text(analise, encoding="utf-8")

        with prof.stage("8. relatorio HTML"):
            if not args.no_report:
                from relatorio import build

                rel = build(out, out / "relatorio.html", 1400)
                print(f"      {rel.name} ({rel.stat().st_size / 1048576:.1f} MB)")

        resumo["tokens_totais"] = client.tokens
        resumo["custo_usd"] = round(client.cost + (fallback.cost if fallback else 0), 6)

    except Exception as exc:
        print(f"ERRO: {exc}")
        resumo["erro"] = str(exc)
        exit_code = 1
    finally:
        prof.stop()
        md = prof.write(resumo)
        print(f"\nmedicoes: {md}")

    if exit_code:
        sys.exit(exit_code)

    print(f"\npasta: {out}")
    print(f"custo: US$ {resumo.get('custo_usd', 0):.4f} | tokens: {resumo.get('tokens_totais', 0)}")
    for d in ("texto", "json", "analise", "medicoes"):
        for f in sorted((out / d).glob("*")):
            print(f"  {f.relative_to(out)}")


if __name__ == "__main__":
    main()
