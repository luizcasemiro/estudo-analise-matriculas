#!/usr/bin/env python3
"""Gera um relatorio HTML auditavel: pagina + caixas de evidencia + alertas.

Uso:
    python relatorio.py resultado/9918
    python relatorio.py resultado/9918 -o revisao.html
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import re
from pathlib import Path

from PIL import Image

from grounding import _valor_no_doc

COR = {
    "exato": "#16a34a",
    "fuzzy": "#d97706",
    "fuzzy_confirmado": "#0d9488",
    "derivado": "#2563eb",
    "nao_verificavel": "#6b7280",
}


def _img_b64(path: Path, width: int) -> tuple[str, tuple[int, int]]:
    im = Image.open(path).convert("RGB")
    if im.width > width:
        im = im.resize((width, int(im.height * width / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=82, optimize=True)
    return base64.b64encode(buf.getvalue()).decode(), im.size


def _short(s, n=70):
    s = "" if s is None else str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def _badge(match: str) -> str:
    cor = COR.get(match, "#64748b")
    return f'<span class="badge" style="background:{cor}">{html.escape(match)}</span>'


def build(outdir: Path, outfile: Path, width: int) -> Path:
    jsons = list((outdir / "json").glob("*.json"))
    jsons = [p for p in jsons if p.name != "fragmentos"]
    if not jsons:
        raise SystemExit("json nao encontrado em " + str(outdir / "json"))
    doc = json.loads(sorted(jsons)[0].read_text(encoding="utf-8"))

    pngs = sorted(
        (outdir / "paginas").glob("page-*-clean.png"),
        key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)),
    )
    if not pngs:
        raise SystemExit("paginas nao encontradas")

    evidencias = doc.get("_evidencias") or {}
    alertas = doc.get("_alertas") or []
    meta = doc.get("_meta") or {}

    itens = []
    for path, ev in evidencias.items():
        valor = _valor_no_doc(doc, path)
        itens.append({
            "path": path,
            "valor": valor,
            "match": ev.get("match", "?"),
            "pagina": ev.get("pagina"),
            "conf": ev.get("conf_ocr"),
            "reocr": ev.get("reocr"),
            "crop": ev.get("crop"),
            "bbox": ev.get("bbox"),
            "linha": ev.get("linha"),
        })
    itens.sort(key=lambda x: (x["pagina"] or 99, x["path"]))

    contagem = {}
    for it in itens:
        contagem[it["match"]] = contagem.get(it["match"], 0) + 1

    # ---------------------------------------------------------------- #
    boxes_por_pagina: dict[int, list[tuple[int, dict]]] = {}
    for i, it in enumerate(itens):
        if it["bbox"] and it["pagina"]:
            boxes_por_pagina.setdefault(it["pagina"], []).append((i, it))

    paginas_html = []
    for n, png in enumerate(pngs, 1):
        b64, (w, h) = _img_b64(png, width)
        caixas = []
        for i, it in boxes_por_pagina.get(n, []):
            x, y, bw, bh = it["bbox"]
            cor = COR.get(it["match"], "#64748b")
            estilo = (
                f"left:{x / w * 100:.3f}%;top:{y / h * 100:.3f}%;"
                f"width:{bw / w * 100:.3f}%;height:{bh / h * 100:.3f}%;"
                f"border-color:{cor}"
            )
            titulo = f"{it['path']} = {_short(it['valor'], 80)} ({it['match']})"
            caixas.append(
                f'<div class="box" id="box-{i}" style="{estilo}" title="{html.escape(titulo)}"></div>'
            )
        paginas_html.append(
            f'<section class="page" id="pag-{n}">'
            f'<h3>Página {n}</h3>'
            f'<div class="canvas" style="aspect-ratio:{w}/{h}">'
            f'<img src="data:image/jpeg;base64,{b64}" alt="página {n}">'
            f'{"".join(caixas)}</div></section>'
        )

    crops_html = ""
    for it in itens:
        if not it.get("crop"):
            continue
        cp = Path(it["crop"])
        if not cp.exists():
            continue
        b64c, _ = _img_b64(cp, 420)
        crops_html += (
            f'<div class="crop"><img src="data:image/jpeg;base64,{b64c}" alt="">'
            f'<small>{html.escape(it["path"])} · {html.escape(str(it["reocr"] or it["match"]))}'
            f' · p{it["pagina"]}</small></div>'
        )
    if not crops_html:
        crops_html = '<small style="color:#94a3b8">nenhum recorte</small>'

    linhas = []
    for i, it in enumerate(itens):
        destino = f'box-{i}' if it["bbox"] else ""
        conf = f'{it["conf"]:.0f}' if isinstance(it["conf"], (int, float)) else "—"
        reocr = f' <small>reocr: {html.escape(str(it["reocr"]))}</small>' if it["reocr"] else ""
        linhas.append(
            f'<tr class="row" data-target="{destino}" data-pag="{it["pagina"] or ""}">'
            f'<td class="path">{html.escape(it["path"])}</td>'
            f'<td>{html.escape(_short(it["valor"], 45))}</td>'
            f'<td>{_badge(it["match"])}{reocr}</td>'
            f'<td class="num">{it["pagina"] or "—"}</td>'
            f'<td class="num">{conf}</td></tr>'
        )

    alertas_html = "".join(
        f'<tr><td>{html.escape(str(a.get("campo","")))}</td>'
        f'<td>{html.escape(str(a.get("tipo","")))}</td>'
        f'<td>{html.escape(str(a.get("detalhe",""))[:160])}</td></tr>'
        for a in alertas
    ) or '<tr><td colspan="3">nenhum alerta</td></tr>'

    cards = [
        ("campos", len(itens)),
        ("exatos", contagem.get("exato", 0)),
        ("fuzzy", contagem.get("fuzzy", 0) + contagem.get("fuzzy_confirmado", 0)),
        ("alertas", len(alertas)),
    ]
    cards_html = "".join(
        f'<div class="card"><span>{v}</span><small>{k}</small></div>' for k, v in cards
    )

    titulo = meta.get("arquivo", outdir.name)
    custo = float(meta.get("custo_extracao_usd", 0) or 0)
    custo_txt = f"custo US$ {custo:.4f}" if custo > 0 else "custo —"
    doc_html = f"""<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8">
<title>Revisão — {html.escape(titulo)}</title>
<style>
:root {{ --bg:#0f172a; --panel:#111827; --line:#1f2937; --txt:#e5e7eb; --muted:#94a3b8; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font:14px/1.45 system-ui,Segoe UI,Roboto,sans-serif; background:#0b1220; color:var(--txt); }}
header {{ padding:18px 24px; border-bottom:1px solid var(--line); background:var(--panel); position:sticky; top:0; z-index:5; }}
header h1 {{ margin:0 0 6px; font-size:18px; }}
header .meta {{ color:var(--muted); font-size:12px; }}
.cards {{ display:flex; gap:10px; margin-top:12px; flex-wrap:wrap; }}
.card {{ background:#0f1a2e; border:1px solid var(--line); border-radius:10px; padding:8px 14px; text-align:center; }}
.card span {{ display:block; font-size:20px; font-weight:700; }}
.card small {{ color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:.04em; }}
.layout {{ display:grid; grid-template-columns:minmax(400px,540px) 1fr; gap:18px; padding:18px 24px 60px; align-items:start; }}
aside {{ position:sticky; top:96px; max-height:calc(100vh - 120px); overflow:auto; background:var(--panel); border:1px solid var(--line); border-radius:12px; }}
aside h2 {{ font-size:13px; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); padding:12px 14px 0; margin:0; }}
table {{ width:100%; border-collapse:collapse; font-size:12px; }}
th, td {{ text-align:left; padding:5px 8px; border-bottom:1px solid #1b2536; vertical-align:top; }}
th {{ color:var(--muted); font-weight:600; position:sticky; top:0; background:var(--panel); }}
tr.row {{ cursor:pointer; }}
tr.row:hover {{ background:#172236; }}
td.path {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:10.5px; color:#93c5fd; max-width:230px; overflow-wrap:anywhere; }}
td.num {{ text-align:right; color:var(--muted); white-space:nowrap; }}
.badge {{ display:inline-block; padding:1px 7px; border-radius:999px; font-size:10px; font-weight:700; color:#04120a; }}
.page {{ margin-bottom:26px; }}
.page h3 {{ margin:0 0 8px; font-size:14px; color:var(--muted); font-weight:600; }}
.canvas {{ position:relative; background:#fff; border-radius:8px; overflow:hidden; box-shadow:0 8px 24px rgba(0,0,0,.35); }}
.canvas img {{ display:block; width:100%; height:100%; }}
.box {{ position:absolute; border:2px solid #16a34a; background:rgba(22,163,74,.10); border-radius:2px; transition:background .15s, box-shadow .15s; }}
.box.hl {{ background:rgba(250,204,21,.35); box-shadow:0 0 0 3px rgba(250,204,21,.6); }}
.legend {{ display:flex; gap:12px; flex-wrap:wrap; color:var(--muted); font-size:11px; margin-top:8px; }}
.legend i {{ display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:4px; }}
.alertas {{ margin-top:18px; }}
.crops {{ margin-top:18px; padding:0 14px 16px; }}
.crops .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(160px,1fr)); gap:10px; }}
.crop {{ background:#0b1220; border:1px solid var(--line); border-radius:8px; padding:6px; }}
.crop img {{ width:100%; display:block; background:#fff; border-radius:4px; }}
.crop small {{ display:block; color:var(--muted); font-size:10px; margin-top:4px; overflow-wrap:anywhere; }}
.alertas h2 {{ font-size:13px; text-transform:uppercase; color:#fca5a5; }}
@media print {{ aside {{ display:none; }} .layout {{ grid-template-columns:1fr; }} header {{ position:static; }} }}
</style></head><body>
<header>
  <h1>{html.escape(titulo)}</h1>
  <div class="meta">modelo {html.escape(str(meta.get("modelo","—")))} · {meta.get("paginas","?")} páginas ·
  {custo_txt} · {html.escape(str(meta.get("gerado_em","")))}</div>
  <div class="cards">{cards_html}</div>
</header>
<div class="layout">
<aside>
  <h2>Campos extraídos</h2>
  <table><thead><tr><th>campo</th><th>valor</th><th>match</th><th>pág</th><th>conf</th></tr></thead>
  <tbody>{"".join(linhas)}</tbody></table>
  <div class="alertas"><h2 style="color:#fca5a5">Alertas</h2>
  <table><thead><tr><th>campo</th><th>tipo</th><th>detalhe</th></tr></thead>
  <tbody>{alertas_html}</tbody></table></div>
  <div class="crops"><h2 style="color:#fbbf24">Recortes de dúvida</h2>
  <div class="grid">{crops_html}</div></div>
  <div class="legend">
    <span><i style="background:{COR['exato']}"></i>exato</span>
    <span><i style="background:{COR['fuzzy']}"></i>fuzzy</span>
    <span><i style="background:{COR['fuzzy_confirmado']}"></i>confirmado por crop</span>
    <span><i style="background:{COR['derivado']}"></i>derivado</span>
  </div>
</aside>
<main>{"".join(paginas_html)}</main>
</div>
<script>
document.querySelectorAll('tr.row').forEach(function (tr) {{
  tr.addEventListener('click', function () {{
    var id = tr.getAttribute('data-target');
    var pag = tr.getAttribute('data-pag');
    if (pag) document.getElementById('pag-' + pag).scrollIntoView({{behavior:'smooth', block:'center'}});
    if (!id) return;
    var b = document.getElementById(id);
    if (!b) return;
    b.classList.add('hl');
    setTimeout(function () {{ b.classList.remove('hl'); }}, 2200);
  }});
}});
</script>
</body></html>"""
    outfile.write_text(doc_html, encoding="utf-8")
    return outfile


def main() -> None:
    ap = argparse.ArgumentParser(description="Relatorio HTML de revisao/auditoria.")
    ap.add_argument("outdir")
    ap.add_argument("-o", "--output", default=None)
    ap.add_argument("--width", type=int, default=1400)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outfile = Path(args.output) if args.output else outdir / "relatorio.html"
    path = build(outdir, outfile, args.width)
    print(f"relatorio: {path} ({path.stat().st_size / 1048576:.1f} MB)")


if __name__ == "__main__":
    main()
