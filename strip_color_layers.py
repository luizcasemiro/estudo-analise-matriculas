#!/usr/bin/env python3
"""
Remove as camadas coloridas (imagens RGB/CMYK com alpha) de um PDF,
preservando a camada monocromatica (o scan em tons de cinza).

Util para PDFs do ONR/registradores, onde a pagina e um scan cinza e por
cima sao desenhadas faixas, marcas d'agua e tarjas coloridas em XObjects
separados. Removendo esses XObjects o texto original fica limpo.

Uso:
    python strip_color_layers.py entrada.pdf -o saida.pdf
    python strip_color_layers.py entrada.pdf -o saida.pdf --dry-run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pikepdf
from pikepdf import Name


def color_image_names(page: pikepdf.Page) -> set[str]:
    """XObjects coloridos que sao OVERLAYS (nao o scan principal).

    So remove quando a pagina tem uma base em tons de cinza; e o colorido
    precisa ter SMask (transparencia) ou area bem menor que a base.
    """
    resources = page.Resources or {}
    imgs = [
        (str(name), obj)
        for name, obj in (resources.get("/XObject") or {}).items()
        if obj.get("/Subtype") == "/Image"
    ]
    cinza = [(n, o) for n, o in imgs if str(o.get("/ColorSpace")) in ("/DeviceGray", "/G")]
    if not cinza:
        return set()
    area_base = max(int(o.get("/Width")) * int(o.get("/Height")) for _, o in cinza)

    nomes: set[str] = set()
    for name, obj in imgs:
        if str(obj.get("/ColorSpace")) in ("/DeviceGray", "/G"):
            continue
        area = int(obj.get("/Width")) * int(obj.get("/Height"))
        if obj.get("/SMask") or area < 0.3 * area_base:
            nomes.add(name)
    return nomes


def strip_page(pdf: pikepdf.Pdf, page: pikepdf.Page, names: set[str]) -> int:
    if not names:
        return 0
    instructions = pikepdf.parse_content_stream(page)
    kept = []
    removed = 0
    for inst in instructions:
        if str(inst.operator) == "Do" and inst.operands:
            target = inst.operands[0]
            if isinstance(target, pikepdf.Name) and str(target) in names:
                removed += 1
                continue
        kept.append(inst)
    if removed:
        data = pikepdf.unparse_content_stream(kept)
        if isinstance(data, str):
            data = data.encode("latin-1")
        page.Contents = pikepdf.Stream(pdf, data)
    return removed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pdf")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-footer", action="store_true",
                    help="nao implementado: mantem tudo (apenas lista)")
    args = ap.parse_args()

    src = Path(args.pdf)
    if not src.exists():
        sys.exit(f"nao encontrado: {src}")

    pdf = pikepdf.open(src, allow_overwriting_input=False)
    total = 0
    for i, page in enumerate(pdf.pages, 1):
        names = color_image_names(page)
        if args.dry_run:
            print(f"pag {i}: {len(names)} camada(s) colorida(s): {sorted(names)}")
            continue
        removed = strip_page(pdf, page, names)
        total += removed
        print(f"pag {i}: {removed} camada(s) removida(s)")

    if args.dry_run:
        return

    pdf.save(args.output)
    print(f"salvo: {args.output} ({total} camadas removidas)")


if __name__ == "__main__":
    main()
