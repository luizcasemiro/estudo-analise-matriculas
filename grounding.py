#!/usr/bin/env python3
"""Grounding: ancora cada valor extraido no texto/posicao do OCR.

- exato / fuzzy / nao_ancorado
- valor nao ancorado em campo critico vira null + alerta
- re-OCR localizado (crop com padding, 2x, psm 7) para confirmar fuzzy
"""

from __future__ import annotations

import difflib
import json
import os
import re
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import cv2


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s.lower()).strip()


def norm_alnum(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


@dataclass
class OcrLine:
    pagina: int
    texto: str
    ntexto: str
    nalnum: str
    squash: str
    bbox: tuple[int, int, int, int]
    conf: float


def _parse_tsv(path: Path, pagina: int) -> list[OcrLine]:
    grupos: dict[tuple, list] = {}
    for raw in path.read_text(encoding="utf-8").splitlines()[1:]:
        p = raw.split("\t")
        if len(p) < 12 or not p[11].strip():
            continue
        try:
            conf = float(p[10])
        except ValueError:
            continue
        key = (int(p[2]), int(p[3]), int(p[4]))
        grupos.setdefault(key, []).append(
            (int(p[6]), int(p[7]), int(p[8]), int(p[9]), conf, p[11])
        )

    linhas = []
    for key in sorted(grupos):
        words = grupos[key]
        words.sort(key=lambda w: w[0])
        left = min(w[0] for w in words)
        top = min(w[1] for w in words)
        right = max(w[0] + w[2] for w in words)
        bottom = max(w[1] + w[3] for w in words)
        confs = [w[4] for w in words if w[4] >= 0]
        texto = " ".join(w[5] for w in words)
        linhas.append(OcrLine(
            pagina=pagina,
            texto=texto,
            ntexto=norm_text(texto),
            nalnum=norm_alnum(texto),
            squash=re.sub(r"[^a-z0-9]", "", norm_alnum(texto)),
            bbox=(left, top, right - left, bottom - top),
            conf=round(sum(confs) / len(confs), 1) if confs else 0.0,
        ))
    return linhas


def build_index(tsv_paths: list[Path]) -> list[OcrLine]:
    index: list[OcrLine] = []
    for i, path in enumerate(tsv_paths, 1):
        if not path.exists():
            continue
        linhas = _parse_tsv(path, i)
        index.extend(linhas)
        # janelas de 2 e 3 linhas: valores que quebram no meio (area, endereco)
        for janela in (2, 3):
            for j in range(len(linhas) - janela + 1):
                bloco = linhas[j : j + janela]
                x = min(l.bbox[0] for l in bloco)
                y = min(l.bbox[1] for l in bloco)
                x2 = max(l.bbox[0] + l.bbox[2] for l in bloco)
                y2 = max(l.bbox[1] + l.bbox[3] for l in bloco)
                texto = " ".join(l.texto for l in bloco)
                conf = sum(l.conf for l in bloco) / len(bloco)
                index.append(OcrLine(
                    pagina=i,
                    texto=texto,
                    ntexto=norm_text(texto),
                    nalnum=norm_alnum(texto),
                    squash=re.sub(r"[^a-z0-9]", "", norm_alnum(texto)),
                    bbox=(x, y, x2 - x, y2 - y),
                    conf=round(conf, 1),
                ))
    return index


# --------------------------------------------------------------------------- #
def _candidatos(valor) -> list[str]:
    if isinstance(valor, bool):
        return []
    if isinstance(valor, (int, float)):
        v = float(valor)
        if v.is_integer():
            inteiro = f"{int(v)}"
            mil = f"{int(v):,}".replace(",", ".")
            return [inteiro, mil, f"{mil},00", f"{inteiro},00"]
        txt = f"{v:.2f}"
        return [txt, txt.replace(".", ",")]

    s = str(valor).strip()
    cands = [s]
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        ano, mes, dia = m.groups()
        cands += [f"{dia}/{mes}/{ano}", f"{dia}.{mes}.{ano}", f"{dia}/{mes}/{ano[2:]}", f"{dia}.{mes}.{ano[2:]}"]
    return cands


def _exato(valor: str, index: list[OcrLine]) -> OcrLine | None:
    alvo = norm_text(valor)
    if len(alvo) < 2:
        return None
    curto = len(alvo) <= 3
    alvo_sq = re.sub(r"[^a-z0-9]", "", norm_alnum(valor))
    digitos = re.sub(r"\D", "", str(valor))
    achados = []
    for linha in index:
        ok = False
        if curto:
            ok = bool(re.search(rf"(?<![a-z0-9]){re.escape(alvo)}(?![a-z0-9])", linha.ntexto))
        else:
            ok = alvo in linha.ntexto
            if not ok and len(alvo_sq) >= 4:
                ok = alvo_sq in linha.squash
            if not ok and len(digitos) >= 4 and digitos in re.sub(r"\D", "", linha.texto):
                ok = True
        if ok:
            achados.append(linha)
    if not achados:
        return None
    # prioriza a linha mais curta (menos contexto ao redor) e de maior confianca
    achados.sort(key=lambda l: (len(l.texto), -l.conf))
    return achados[0]


def _fuzzy(valor: str, index: list[OcrLine]) -> tuple[OcrLine, float] | None:
    tokens = norm_alnum(valor).split()
    if not tokens:
        return None
    if len(tokens) == 1 and len(tokens[0]) < 4:
        return None
    melhor, melhor_score = None, 0.0
    for linha in index:
        lt = linha.nalnum.split()
        if not lt:
            continue
        ok = 0
        for tok in tokens:
            if tok in lt or any(difflib.SequenceMatcher(None, tok, w).ratio() >= 0.80 for w in lt):
                ok += 1
        cobertura = ok / len(tokens)
        score = cobertura + 0.0005 * linha.conf
        # aceita 2/3 tokens (nome com 1 letra lida errada: KUTNEY x KUTNEJ)
        if cobertura >= 0.65 and score > melhor_score:
            melhor, melhor_score = linha, score
    if melhor is None:
        return None
    return melhor, round(min(melhor_score, 1.0), 3)


def ground(valor, index: list[OcrLine]) -> dict | None:
    for cand in _candidatos(valor):
        linha = _exato(cand, index)
        if linha is not None:
            return {
                "match": "exato",
                "pagina": linha.pagina,
                "bbox": list(linha.bbox),
                "conf_ocr": linha.conf,
                "linha": linha.texto[:120],
            }
    res = _fuzzy(str(valor), index)
    if res:
        linha, score = res
        return {
            "match": "fuzzy",
            "score": score,
            "pagina": linha.pagina,
            "bbox": list(linha.bbox),
            "conf_ocr": linha.conf,
            "linha": linha.texto[:120],
        }
    return None


# --------------------------------------------------------------------------- #
SKIP_KEYS = {"descricao", "observacoes", "metodo", "pagina", "percentual", "tipo"}
SKIP_PATHS = {"imovel.area_ha", "imovel.tipo"}


def _iter_scalars(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            novo = f"{path}.{k}" if path else k
            if isinstance(v, (dict, list)):
                yield from _iter_scalars(v, novo)
            elif v is not None and not isinstance(v, (dict, list)):
                yield novo, obj, k
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            novo = f"{path}[{i}]"
            if isinstance(v, (dict, list)):
                yield from _iter_scalars(v, novo)
            elif v is not None:
                yield novo, obj, i


def _critico(path: str, key: str) -> bool:
    if path.startswith("_") or path.startswith("titularidade_atual"):
        return False
    if path in SKIP_PATHS:
        return False
    segmentos = re.split(r"[.\[\]]", path)
    if any(seg in SKIP_KEYS for seg in segmentos):
        return False
    return True


def apply_grounding(doc: dict, index: list[OcrLine]) -> dict:
    evidencias, alertas = {}, []
    for path, parent, key in list(_iter_scalars(doc)):
        if not _critico(path, key):
            continue
        valor = parent[key]
        ev = ground(valor, index)

        if ev is None and path.endswith(".data"):
            literal = parent.get("data_texto") if isinstance(parent, dict) else None
            ev2 = ground(literal, index) if literal else None
            if ev2:
                ev = dict(ev2, match="derivado", origem="data_texto")

        if ev:
            evidencias[path] = ev
            if ev["match"] == "fuzzy" and ev.get("conf_ocr", 0) < 60:
                alertas.append({"campo": path, "tipo": "ocr_baixa_confianca",
                                "detalhe": f"conf {ev['conf_ocr']}"})
        elif len(norm_text(str(valor))) < 3:
            evidencias[path] = {"match": "nao_verificavel"}
            alertas.append({"campo": path, "tipo": "curto_demais",
                            "detalhe": str(valor)[:40]})
        else:
            alertas.append({"campo": path, "tipo": "nao_ancorado",
                            "detalhe": str(valor)[:80]})
            parent[key] = None

    doc["_evidencias"] = evidencias
    doc["_alertas"] = alertas
    return doc


# --------------------------------------------------------------------------- #
def _tess_env() -> dict:
    from pipeline import find_tesseract

    binary, tessdata, libdir = find_tesseract()
    env = os.environ.copy()
    if tessdata:
        env["TESSDATA_PREFIX"] = tessdata
    if libdir:
        env["LD_LIBRARY_PATH"] = libdir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["OMP_THREAD_LIMIT"] = "1"
    return env


def _crop_ocr(png: Path, bbox, binary: str, env: dict,
              save_path: Path | None = None) -> tuple[str, float]:
    img = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return "", 0.0
    h, w = img.shape
    x, y, bw, bh = bbox
    pad_x, pad_y = max(8, int(bw * 0.25)), max(6, int(bh * 0.35))
    x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
    x1, y1 = min(w, x + bw + pad_x), min(h, y + bh + pad_y)
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        return "", 0.0
    crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), crop)

    with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
        p = Path(tmp) / "crop.png"
        cv2.imwrite(str(p), crop)
        best_txt, best_conf = "", 0.0
        for psm in ("7", "6"):
            out = subprocess.run(
                [binary, str(p), "stdout", "-l", "por", "--psm", psm, "tsv"],
                env=env, capture_output=True, text=True,
            ).stdout
            linhas = _parse_tsv_text(out)
            if not linhas:
                continue
            conf = sum(l.conf for l in linhas) / len(linhas)
            txt = " ".join(l.texto for l in linhas)
            if conf > best_conf:
                best_txt, best_conf = txt, conf
        return best_txt, round(best_conf, 1)


def _parse_tsv_text(tsv: str) -> list[OcrLine]:
    tmp = Path(tempfile.mkstemp(suffix=".tsv", dir="/tmp/opencode")[1])
    try:
        tmp.write_text(tsv, encoding="utf-8")
        return _parse_tsv(tmp, 1)
    finally:
        tmp.unlink(missing_ok=True)


def _slug(path: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", path).strip("_")[:80]


def reocr_confirm(doc: dict, pages: list[Path], crops_dir: Path | None = None,
                  max_campos: int = 40) -> None:
    from pipeline import find_tesseract

    binary, _, _ = find_tesseract()
    if not binary:
        return
    env = _tess_env()
    evid = doc.get("_evidencias") or {}
    alvos = [
        (path, ev) for path, ev in evid.items()
        if ev.get("match") in ("fuzzy", "fuzzy_confirmado") or ev.get("conf_ocr", 100) < 65
    ][:max_campos]
    manifesto = []

    for path, ev in alvos:
        pagina = ev.get("pagina")
        if not pagina or pagina > len(pages):
            continue
        # janelas de 2-3 linhas viram crops ruins: so re-OCR de linha unica
        if ev["bbox"][3] > 110:
            ev["reocr"] = "ignorado_multilinha"
            continue
        valor = _valor_no_doc(doc, path)
        if valor is None:
            continue
        destino = None
        if crops_dir is not None:
            destino = crops_dir / f"p{pagina:02d}_{_slug(path)}.png"
        txt, conf = _crop_ocr(pages[pagina - 1], ev["bbox"], binary, env, destino)
        if not txt:
            continue
        obtido = norm_alnum(txt).split()
        cands = _candidatos(valor)
        if path.endswith(".data"):
            cands.append(_valor_no_doc(doc, path.rsplit(".", 1)[0] + ".data_texto") or "")
        melhor = 0.0
        for cand in cands:
            tokens = [t for t in norm_alnum(str(cand)).split() if len(t) >= 2]
            if not tokens:
                continue
            ok = sum(
                1 for t in tokens
                if t in obtido or any(difflib.SequenceMatcher(None, t, o).ratio() >= 0.8 for o in obtido)
            )
            melhor = max(melhor, ok / len(tokens))
        if melhor >= 0.8:
            ev["reocr"] = "confirmado"
            ev["conf_reocr"] = conf
            if ev["match"] == "fuzzy":
                ev["match"] = "fuzzy_confirmado"
        elif conf >= 80 and melhor < 0.4:
            ev["reocr"] = "divergente"
            ev["texto_reocr"] = txt[:120]
            doc.setdefault("_alertas", []).append({
                "campo": path, "tipo": "reocr_divergente",
                "detalhe": f"OCR local: {txt[:80]}",
            })
        else:
            ev["reocr"] = "inconclusivo"

        if destino is not None:
            ev["crop"] = str(destino)
            manifesto.append({
                "campo": path, "pagina": pagina, "bbox": ev["bbox"],
                "match": ev["match"], "conf_ocr": ev.get("conf_ocr"),
                "conf_reocr": conf, "reocr": ev["reocr"],
                "arquivo": str(destino.name), "valor": str(valor)[:120],
            })

    save_manifest(crops_dir, manifesto)


def save_manifest(crops_dir: Path, manifesto: list[dict]) -> None:
    if crops_dir is None:
        return
    crops_dir.mkdir(parents=True, exist_ok=True)
    (crops_dir / "manifest.json").write_text(
        json.dumps(manifesto, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _valor_no_doc(doc: dict, path: str):
    cur = doc
    for parte in re.findall(r"[^.\[\]]+|\[\d+\]", path):
        if parte.startswith("["):
            i = int(parte[1:-1])
            if not isinstance(cur, list) or i >= len(cur):
                return None
            cur = cur[i]
        else:
            if not isinstance(cur, dict) or parte not in cur:
                return None
            cur = cur[parte]
    return cur
