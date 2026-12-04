#!/usr/bin/env python3
"""Checagens deterministicas de dominio: CPF/CNPJ, datas, cadeia dominial, area e numeracao."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).strip().upper()


def _tokens(s: str) -> set[str]:
    return {t for t in _norm(s).split() if len(t) >= 3}


def cpf_valido(cpf: str) -> bool:
    d = [int(c) for c in re.sub(r"\D", "", cpf or "")]
    if len(d) != 11 or len(set(d)) == 1:
        return False
    for n in (9, 10):
        soma = sum(d[i] * (n + 1 - i) for i in range(n))
        if (soma * 10) % 11 % 10 != d[n]:
            return False
    return True


def cnpj_valido(cnpj: str) -> bool:
    d = [int(c) for c in re.sub(r"\D", "", cnpj or "")]
    if len(d) != 14 or len(set(d)) == 1:
        return False
    pesos1 = [5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]
    pesos2 = [6] + pesos1
    for pesos, pos in ((pesos1, 12), (pesos2, 13)):
        soma = sum(v * p for v, p in zip(d, pesos))
        dig = 0 if soma % 11 < 2 else 11 - soma % 11
        if dig != d[pos]:
            return False
    return True


def data_valida(s: str) -> bool:
    try:
        datetime.strptime(str(s), "%Y-%m-%d")
        return True
    except (ValueError, TypeError):
        return False


def _parse_data_texto(t: str) -> str | None:
    m = re.match(r"(\d{1,2})[./-](\d{1,2})[./-](\d{2,4})", (t or "").strip())
    if not m:
        return None
    dia, mes, ano = m.groups()
    ano = int(ano)
    if ano < 100:
        ano = 1900 + ano if ano > 40 else 2000 + ano
    try:
        return datetime(ano, int(mes), int(dia)).strftime("%Y-%m-%d")
    except ValueError:
        return None


def _cadeia(doc: dict) -> list[dict]:
    from pipeline import _ato_date_key, _is_transfer

    atos = [a for a in (doc.get("atos") or []) if _is_transfer(a)]
    atos.sort(key=lambda a: (_ato_date_key(a), a.get("pagina") or 0))
    return atos


def run_checks(doc: dict) -> list[dict]:
    alertas: list[dict] = []

    for i, p in enumerate(doc.get("proprietarios") or []):
        cpf = p.get("cpf")
        if cpf and re.fullmatch(r"[\d.\-/]{11,}", str(cpf)):
            digitos = re.sub(r"\D", "", str(cpf))
            if len(digitos) == 11 and not cpf_valido(cpf):
                alertas.append({"campo": f"proprietarios[{i}].cpf", "tipo": "cpf_invalido",
                                "detalhe": str(cpf)})

    for i, a in enumerate(doc.get("atos") or []):
        if a.get("data") and not data_valida(a["data"]):
            alertas.append({"campo": f"atos[{i}].data", "tipo": "data_invalida",
                            "detalhe": str(a["data"])})
        if a.get("data") and a.get("data_texto"):
            esperado = _parse_data_texto(a["data_texto"])
            if esperado and esperado != a["data"]:
                alertas.append({"campo": f"atos[{i}].data", "tipo": "data_divergente",
                                "detalhe": f"{a['data']} vs literal {a['data_texto']}"})

    cadeia = _cadeia(doc)
    conhecidos: set[str] = set()
    for ato in cadeia:
        transmitentes = set().union(*(_tokens(n) for n in ato.get("transmitentes") or [])) \
            if ato.get("transmitentes") else set()
        if conhecidos and transmitentes and not (transmitentes & conhecidos):
            alertas.append({
                "campo": "atos",
                "tipo": "cadeia_dominial_quebrada",
                "detalhe": f"{ato.get('tipo')}: transmitentes {sorted(transmitentes)[:3]} "
                           f"nao constam como adquirentes anteriores",
            })
        adquirentes = set().union(*(_tokens(n) for n in ato.get("adquirentes") or [])) \
            if ato.get("adquirentes") else set()
        conhecidos |= adquirentes

    im = doc.get("imovel") or {}
    texto = im.get("area_texto") or ""
    m2 = re.search(r"(\d{1,3}(?:\.\d{3})*(?:,\d+)?)\s*m(?:2|²)", texto.replace(" ", ""))
    ha = im.get("area_ha")
    if m2 and ha:
        try:
            m2v = float(m2.group(1).replace(".", "").replace(",", "."))
            if abs(float(ha) * 10000 - m2v) / m2v > 0.01:
                alertas.append({"campo": "imovel.area_ha", "tipo": "area_divergente",
                                "detalhe": f"{ha} ha vs {m2v} m2"})
        except ValueError:
            pass
    alq = re.search(r"([\d.,]+)\s*alqueires", texto, re.IGNORECASE)
    if alq and m2 and ha:
        try:
            alqv = float(alq.group(1).replace(".", "").replace(",", "."))
            m2v = float(m2.group(1).replace(".", "").replace(",", "."))
            if abs(m2v / alqv - 24200) / 24200 > 0.10:
                alertas.append({"campo": "imovel.area_ha", "tipo": "alqueire_divergente",
                                "detalhe": f"{m2v / alqv:.0f} m2/alqueire"})
        except (ValueError, ZeroDivisionError):
            pass

    vistos: dict[tuple[str, int], str] = {}
    for i, a in enumerate(doc.get("atos") or []):
        m = re.match(r"\s*([A-Za-z]+)\s*[-–]?\s*(\d+)", a.get("tipo") or "")
        if not m:
            continue
        chave = (m.group(1).upper(), int(m.group(2)))
        from pipeline import _ato_date_key

        ano = _ato_date_key(a)[:4]
        if chave in vistos and vistos[chave] != ano:
            alertas.append({"campo": f"atos[{i}].tipo", "tipo": "numeracao_repetida",
                            "detalhe": f"{m.group(0)} em anos diferentes ({vistos[chave]}, {ano})"})
        vistos.setdefault(chave, ano)

    return alertas
