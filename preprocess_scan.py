#!/usr/bin/env python3
"""
Pre-processamento de PDF digitalizado (foto/scan) para OCR.

Pipeline por pagina:
  1. renderiza o PDF em imagem (pdftoppm)
  2. opcionalmente detecta o documento e corrige a perspectiva (--crop)
  3. endireita (deskew) pelo perfil de projecao das linhas de texto
  4. corta faixas uniformes nas bordas (molduras/funduras do scan)
  5. achata o fundo (remove sombra/gradiente de iluminacao)
  6. aumenta o contraste local (CLAHE) + unsharp mask
  7. grava PNG limpo + PDF reconstruido (e, opcionalmente, versao binarizada)

Uso:
    python preprocess_scan.py entrada.pdf -o saida/ [--dpi 300] [--binary] [--crop]

Requer: opencv-python, numpy, pillow (venv), pdftoppm (poppler-utils).
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image

# execucao 100% CPU: desliga o backend OpenCL (nao usamos UMat de qualquer forma)
cv2.ocl.setUseOpenCL(False)

ROOT = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------- #
# Deteccao de orientacao (pagina virada)
# --------------------------------------------------------------------------- #
def _find_tesseract() -> tuple[str | None, str | None, str | None]:
    candidates = []
    if os.getenv("TESSERACT_BIN"):
        candidates.append(os.environ["TESSERACT_BIN"])
    candidates.append(os.path.join(ROOT, ".tools", "tesseract", "usr", "bin", "tesseract"))
    which = shutil.which("tesseract")
    if which:
        candidates.append(which)
    for binary in candidates:
        if not binary or not os.path.exists(binary):
            continue
        prefix = os.path.dirname(os.path.dirname(binary))
        tessdata = os.path.join(prefix, "share", "tesseract-ocr")
        if os.path.isdir(tessdata):
            subs = [d for d in glob.glob(os.path.join(tessdata, "*", "tessdata")) if os.path.isdir(d)]
            tessdata = subs[0] if subs else tessdata
        else:
            tessdata = None
        libs = glob.glob(os.path.join(prefix, "lib", "*linux-gnu*"))
        return binary, tessdata, (libs[0] if libs else None)
    return None, None, None


def detect_orientation(path: str, min_confidence: float = 2.0) -> int:
    """Angulo (0/90/180/270, horario) para deixar a pagina em pe, via OSD."""
    binary, tessdata, libdir = _find_tesseract()
    if not binary:
        print("  orientacao: tesseract ausente, assumindo 0")
        return 0
    env = os.environ.copy()
    if tessdata:
        env["TESSDATA_PREFIX"] = tessdata
    if libdir:
        env["LD_LIBRARY_PATH"] = libdir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    try:
        out = subprocess.run(
            [binary, path, "-", "--psm", "0", "-l", "osd"],
            capture_output=True, text=True, env=env, timeout=60,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return 0
    rot = re.search(r"Rotate:\s*(\d+)", out)
    conf = re.search(r"Orientation confidence:\s*([\d.]+)", out)
    if not rot:
        return 0
    if conf and float(conf.group(1)) < min_confidence:
        print(f"  orientacao: confianca baixa ({conf.group(1)}), mantendo 0")
        return 0
    return int(rot.group(1)) % 360


def apply_rotation(img: np.ndarray, angle: int) -> np.ndarray:
    if angle == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def decolor(
    img: np.ndarray, mode: str, threshold: float = 15.0, min_area: int = 200,
    alpha: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Zera a cor da pagina.

    mode="desaturate": remove a croma mantendo a luminancia (equivale a cinza).
    mode="erase":      objetos coloridos viram branco ("opacidade 0"), como se a
                       camada colorida fosse apagada sobre o papel. Borroes
                       menores que `min_area` sao ignorados (ruido de JPEG).
    mode="fade":       objetos coloridos recebem `alpha` de opacidade sobre o
                       branco (ex.: 0.5 = 50% transparente) e depois o contraste
                       (white_point) empurra o que sobrou para branco.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    a_i = a.astype(np.int16) - 128
    b_i = b.astype(np.int16) - 128
    chroma = np.sqrt(a_i.astype(np.float32) ** 2 + b_i.astype(np.float32) ** 2)

    if mode == "fade":
        raw = (chroma > threshold).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
        mask = np.zeros_like(raw)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                mask[labels == i] = 1
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1).astype(bool)
        out = img.astype(np.float32)
        out[mask] = out[mask] * alpha + 255.0 * (1.0 - alpha)
        return np.clip(out, 0, 255).astype(np.uint8), (mask * 255).astype(np.uint8)

    if mode == "desaturate":
        lab[:, :, 1] = 128
        lab[:, :, 2] = 128
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), (chroma > threshold).astype(np.uint8) * 255

    raw = (chroma > threshold).astype(np.uint8)
    # so remove objetos com area relevante (carimbos, marcas, assinaturas)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    mask = np.zeros_like(raw)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            mask[labels == i] = 1
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    out = img.copy()
    out[mask > 0] = (255, 255, 255)
    return out, mask * 255



# --------------------------------------------------------------------------- #
# Renderizacao
# --------------------------------------------------------------------------- #
def render_pdf(pdf: str, dpi: int, workdir: str) -> list[str]:
    if shutil.which("pdftoppm") is None:
        sys.exit("pdftoppm nao encontrado: instale poppler-utils")

    prefix = os.path.join(workdir, "page")
    subprocess.run(
        ["pdftoppm", "-r", str(dpi), "-png", "-aa", "yes", "-aaVector", "yes", pdf, prefix],
        check=True,
    )
    pages = sorted(glob.glob(prefix + "-*.png"))
    if not pages:
        sys.exit("nenhuma pagina renderizada")
    return pages


# --------------------------------------------------------------------------- #
# Recorte / perspectiva
# --------------------------------------------------------------------------- #
def _order_points(pts: np.ndarray) -> np.ndarray:
    """Ordena 4 pontos: topo-esq, topo-dir, baixo-dir, baixo-esq."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype=np.float32,
    )


def find_document_quad(img: np.ndarray, min_area_ratio: float = 0.35):
    """Retorna o quadrilatero do documento ou None."""
    h, w = img.shape[:2]
    scale = 900.0 / max(h, w)
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 30, 100)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = min_area_ratio * small.shape[0] * small.shape[1]

    best, best_area = None, 0.0
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx) and area > best_area:
            best, best_area = approx, area

    if best is None:
        return None
    return _order_points(best / scale)


def warp_document(img: np.ndarray, quad: np.ndarray, margin: int = 20) -> np.ndarray:
    tl, tr, br, bl = quad
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    dst = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32
    )
    M = cv2.getPerspectiveTransform(quad, dst)
    out = cv2.warpPerspective(img, M, (width, height), flags=cv2.INTER_CUBIC)
    return add_border(out, margin)


def add_border(img: np.ndarray, px: int, value: int = 255) -> np.ndarray:
    if px <= 0:
        return img
    return cv2.copyMakeBorder(img, px, px, px, px, cv2.BORDER_CONSTANT, value=value)


# --------------------------------------------------------------------------- #
# Deskew
# --------------------------------------------------------------------------- #
def estimate_skew(gray: np.ndarray, max_angle: float = 6.0, step: float = 0.25) -> float:
    """Angulo (graus) que maximiza a variancia do perfil horizontal de texto."""
    h, w = gray.shape[:2]
    scale = 1000.0 / max(h, w)
    small = (
        cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if scale < 1
        else gray
    )

    bw = cv2.adaptiveThreshold(
        small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10
    )
    # ignora bordas (molduras/funduras do scan)
    mh, mw = int(0.07 * bw.shape[0]), int(0.05 * bw.shape[1])
    core = bw[mh : bw.shape[0] - mh, mw : bw.shape[1] - mw]
    ch, cw = core.shape

    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-max_angle, max_angle + 1e-6, step):
        M = cv2.getRotationMatrix2D((cw / 2, ch / 2), angle, 1.0)
        rot = cv2.warpAffine(
            core, M, (cw, ch), flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        proj = rot.sum(axis=1, dtype=np.float64)
        score = float(proj.var())
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle


def rotate_expand(img: np.ndarray, angle: float, border: int = 0) -> np.ndarray:
    """Rotaciona sem perder cantos: canvas expandido e preenchido de branco."""
    if abs(angle) < 0.05:
        return img
    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2.0 - cx
    M[1, 2] += nh / 2.0 - cy
    fill = 255 if img.ndim == 2 else (255, 255, 255)
    out = cv2.warpAffine(
        img, M, (nw, nh), flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT, borderValue=fill,
    )
    return add_border(out, border)


# --------------------------------------------------------------------------- #
# Fundo / contraste
# --------------------------------------------------------------------------- #
def trim_borders(gray: np.ndarray, max_frac: float = 0.06, pad: int = 24) -> np.ndarray:
    """Remove faixas uniformes/escuras nas bordas (funduras e molduras do scan)."""
    h, w = gray.shape
    lim_h, lim_w = int(max_frac * h), int(max_frac * w)

    def bounds(vals: np.ndarray, limit: int) -> tuple[int, int]:
        n = len(vals)
        lo = 0
        while lo < limit and (vals[lo] < 70 or vals[lo] > 248):
            lo += 1
        hi = n - 1
        while hi > n - 1 - limit and (vals[hi] < 70 or vals[hi] > 248):
            hi -= 1
        return lo, hi

    rows = gray.mean(axis=1)
    cols = gray.mean(axis=0)
    y0, y1 = bounds(rows, lim_h)
    x0, x1 = bounds(cols, lim_w)

    out = gray[y0 : y1 + 1, x0 : x1 + 1]
    return add_border(out, pad, value=255)


def flatten_background(gray: np.ndarray) -> np.ndarray:
    """Divide a imagem por uma estimativa suave do fundo (corrige gradiente/sombra)."""
    h, w = gray.shape[:2]
    scale = 600.0 / max(h, w)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    k = max(15, int(min(small.shape) * 0.08) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)  # "apaga" o texto
    bg = cv2.GaussianBlur(bg, (0, 0), sigmaX=k / 3.0)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)

    bg = np.maximum(bg, 1).astype(np.float32)
    norm = gray.astype(np.float32) / bg * 255.0
    return np.clip(norm, 0, 255).astype(np.uint8)


def enhance(gray: np.ndarray, clahe_clip: float = 2.5) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    out = clahe.apply(gray)
    blur = cv2.GaussianBlur(out, (0, 0), 1.2)
    return cv2.addWeighted(out, 1.6, blur, -0.6, 0)  # unsharp mask leve


def binarize(gray: np.ndarray, block: int = 41, c: int = 12) -> np.ndarray:
    block = block if block % 2 == 1 else block + 1
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, c
    )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def process_page(
    path: str, crop: bool, do_binary: bool, outdir: str,
    rotate: str = "auto", decolor_mode: str = "off", decolor_threshold: float = 15.0,
    decolor_alpha: float = 0.5, white_point: float = 255.0,
) -> str:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"falha ao ler {path}")

    if rotate == "auto":
        angle360 = detect_orientation(path)
    else:
        angle360 = int(rotate) % 360
    if angle360:
        print(f"  orientacao: girando {angle360} deg")
        img = apply_rotation(img, angle360)

    if decolor_mode != "off":
        img, mask = decolor(img, decolor_mode, decolor_threshold, alpha=decolor_alpha)
        base = os.path.splitext(os.path.basename(path))[0]
        cv2.imwrite(os.path.join(outdir, f"{base}-mask.png"), mask)
        print(f"  decolor ({decolor_mode}): {100.0 * (mask > 0).mean():.2f}% dos pixels")

    if crop:
        quad = find_document_quad(img)
        if quad is not None:
            img = warp_document(img, quad, margin=0)
        else:
            print("  aviso: documento nao detectado, mantendo enquadramento original")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if white_point < 255:
        # "mais contraste": tudo acima do ponto de branco vira branco puro
        gray = np.clip(gray.astype(np.float32) * (255.0 / max(white_point, 1)), 0, 255).astype(np.uint8)
    # estima o angulo no original (mais confiavel que depois do warp)
    angle = estimate_skew(gray)
    print(f"  deskew: {angle:+.2f} deg")
    gray = rotate_expand(gray, angle, border=8)
    gray = trim_borders(gray)
    gray = flatten_background(gray)
    gray = enhance(gray)

    base = os.path.splitext(os.path.basename(path))[0]
    clean_path = os.path.join(outdir, f"{base}-clean.png")
    cv2.imwrite(clean_path, gray, [cv2.IMWRITE_PNG_COMPRESSION, 3])

    if do_binary:
        cv2.imwrite(os.path.join(outdir, f"{base}-bw.png"), binarize(gray))

    return clean_path


def build_pdf(pngs: list[str], pdf_path: str, dpi: int) -> None:
    images = [Image.open(p).convert("L") for p in pngs]
    images[0].save(
        pdf_path, "PDF", resolution=float(dpi), save_all=True, append_images=images[1:]
    )


def make_preview(png: str, dest: str, width: int = 900) -> None:
    im = Image.open(png)
    h = int(im.height * width / im.width)
    im.resize((width, h), Image.LANCZOS).save(dest, "JPEG", quality=82)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-processa PDF digitalizado para OCR.")
    ap.add_argument("pdf")
    ap.add_argument("-o", "--outdir", default="preprocessado")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--binary", action="store_true", help="gera tambem versao binarizada")
    ap.add_argument(
        "--crop", action="store_true",
        help="detecta o documento e corrige perspectiva (fotos com fundo visivel)",
    )
    ap.add_argument("--preview", action="store_true", help="gera previas JPEG para conferencia")
    ap.add_argument(
        "--rotate", default="auto", choices=["auto", "0", "90", "180", "270"],
        help="orientacao da pagina: auto (OSD do Tesseract) ou forcar um angulo horario",
    )
    ap.add_argument(
        "--decolor", default="off", choices=["off", "desaturate", "erase", "fade"],
        help="off | desaturate | erase (colorido -> branco) | fade (opacidade parcial)",
    )
    ap.add_argument("--decolor-alpha", type=float, default=0.5,
                    help="opacidade restante no modo fade (0.5 = 50%% transparente)")
    ap.add_argument("--white-point", type=float, default=255.0,
                    help="nivel acima do qual vira branco (ex.: 150); 255 desliga")
    ap.add_argument("--decolor-threshold", type=float, default=15.0,
                    help="limiar de croma no espaco LAB (padrao 15)")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
        pages = render_pdf(args.pdf, args.dpi, tmp)
        print(f"{len(pages)} pagina(s) renderizada(s) a {args.dpi} dpi")
        cleaned = []
        for i, page in enumerate(pages, 1):
            print(f"pagina {i}/{len(pages)}")
            png = process_page(
                page, args.crop, args.binary, args.outdir, args.rotate,
                args.decolor, args.decolor_threshold, args.decolor_alpha,
                args.white_point,
            )
            cleaned.append(png)
            if args.preview:
                make_preview(png, os.path.join(args.outdir, f"prev-{i}.jpg"))

    out_pdf = os.path.join(
        args.outdir, os.path.splitext(os.path.basename(args.pdf))[0] + "-pre.pdf"
    )
    build_pdf(cleaned, out_pdf, args.dpi)
    print(f"PDF limpo: {out_pdf}")


if __name__ == "__main__":
    main()
