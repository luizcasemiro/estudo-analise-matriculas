# Referências — OCR híbrido e anti-alucinação

Levantamento feito em dezembro/2026 para fundamentar o pipeline deste
repositório (Tesseract + visão LLM + validação determinística). As fontes
misturam artigos revisados por pares, benchmarks e blogs de engenharia;
a coluna **tipo** deixa isso explícito.

## 1. Arquitetura híbrida (OCR → LLM)

| Fonte | Tipo | Achado principal |
|---|---|---|
| [Parsli — LLM OCR vs Traditional OCR (2026)](https://parsli.co/blog/real-cost-llm-ocr-document-extraction) | blog | Padrão de produção: OCR primeiro (barato), LLM para interpretar, visão só como fallback |
| [iunera — Receipt OCR with LLMs vs Tesseract](https://www.iunera.com/kraken/enterprise-ai/receipt-ocr-with-llms-vs-tesseract-what-actually-changed) | blog | “O ganho não foi OCR melhor, foi interpretação”; OCR + LLM + validação |
| [idp-software — OCR to LLM Migration Guide](https://idp-software.com/guides/ocr-to-llm-migration-guide) | blog | OCR dedicado supera LLM em reconhecimento puro; LLM para semântica, com guardrails |
| [Hacker News — alucinação em OCR com LLM](https://news.ycombinator.com/item?id=43046272) | discussão | Relatos de que correção via LLM piora números/abreviações que o OCR já lia certo |

**Conclusão prática:** o Tesseract é a fonte literal; o LLM não deve
“reescrever” o documento, apenas estruturar e resolver ambiguidades.

## 2. Grounding e proveniência

| Fonte | Tipo | Achado |
|---|---|---|
| [Nutrient — How to catch hallucinated values](https://www.nutrient.io/blog/extraction-hallucination-detection) | blog | Cinco tipos de erro (inventado, deslocado, mal lido, transformado, forçado); grounding por `match` + bbox; schema **não** detecta alucinação |
| [LMDX — Google (arXiv 2309.10952)](https://arxiv.org/abs/2309.10952) | paper | Localiza cada valor extraído no documento (grounding) |
| [AEVS — MDPI (2026)](https://www.mdpi.com/2073-431X/15/3/178) | paper | Anchor-extraction-verification-supplement com proveniência em nível de caractere |
| [Value-in-OCR match (arXiv 2606.24420)](https://arxiv.org/html/2606.24420v1) | paper | Métrica binária: o valor existe no texto OCR? Detecta valores inventados |
| [grounding-benchmark](https://huggingface.co/datasets/nutrientdocs/grounding-benchmark) | dataset | Casos difíceis: célula adjacente, fator 1.000, sinal trocado, dígitos transpostos |
| [grounding-en (Apache 2.0)](https://huggingface.co/nutrientdocs/grounding-en) | modelo | Pontua se um trecho da fonte sustenta uma afirmação |

**Conclusão prática:** um valor sem trecho de origem é não verificado,
por mais plausível que pareça.

## 3. Pós-correção sem estragar o que já estava certo

| Fonte | Tipo | Achado |
|---|---|---|
| [Greif et al. 2025 — Multimodal LLMs for OCR/NER](https://www.emergentmind.com/topics/post-ocr-document-correction) | paper (resumo) | Imagem + transcrição melhora até **30,7%** vs correção só-texto; Gemini 2.0 Flash + Transkribus: CER normalizado < 1% |
| [EditVeto (arXiv 2611.05539)](https://arxiv.org/html/2611.05539v1) | paper | Reescrever e depois **vetar** edições não suportadas; correção por span isolado é pior que não corrigir |
| [Kanerva et al. 2025 — “No Free Lunches”](https://aclanthology.org/2025.resourceful-1.26.pdf) | paper | LLMs corrigem, mas também alteram texto já correto |
| [The Parse Layer — post-OCR correction](https://theparselayer.com/posts/ocr-post-correction-with-language-models-in-document-pipelines) | blog | Síntese das abordagens; CLOCR-C (Bourne, IJDAR 2025): **−55% CER / −32% WER** com corrupção sintética tipo Markov |

**Conclusão prática:** correção só com âncora (imagem/OCR); toda edição
precisa ser justificável.

## 4. Confiança e roteamento

| Fonte | Tipo | Achado |
|---|---|---|
| [Tesseract confidence ≠ accuracy](https://bluehorizonlabs.io/docunlocked/tesseract-confidence-score) | blog | TSV: filtrar `conf ≥ 0`; limiar serve como **fila de revisão**, calibrar no próprio corpus |
| [Vision Models vs Tesseract (dev.to)](https://dev.to/gabrielanhaia/vision-models-for-ocr-when-they-beat-tesseract-and-when-they-dont-54a6) | blog | `CONFIDENCE_FLOOR = 70`; VLM só abaixo do limiar; “shadow check” em amostra de páginas boas |
| [Low-resolution OCR (arXiv 2105.04515)](https://arxiv.org/pdf/2105.04515) | paper | Votação por maioria entre engines com confiança calibrada |
| [Tesseract LSTM — calibração](https://groups.google.com/g/tesseract-ocr/c/M_C0LTpaWr0/m/RY6VdBWQBwAJ) | lista | Distribuição de confiança é utilizável para threshold/voto |

**Conclusão prática:** confiança não é probabilidade; use como prioridade
de revisão, nunca como prova de acerto.

## 5. Como LLM-OCR falha

| Fonte | Tipo | Achado |
|---|---|---|
| [LlamaIndex — LLM OCR: errors harder to spot](https://www.llamaindex.ai/blog/llm-ocr) | blog | Loops degenerados/repetição de n-gramas; benchmark olmOCR penaliza isso |
| [Why Language Models Hallucinate (arXiv 2509.04664)](https://arxiv.org/abs/2509.04664) | paper | Treino/avaliação recompensam “chutar” em vez de dizer “não sei” |

**Conclusão prática:** detectar repetição e preferir `null` a preencher.

## 6. O que virou código neste repositório

| Técnica | Implementação |
|---|---|
| OCR literal + LLM interpreta | `pipeline.py` (imagem + texto OCR + JSON Schema) |
| Grounding por valor (exato/fuzzy/ausente) | `grounding.py` + `ocr-pag-N.tsv` |
| Campo crítico sem âncora → `null` + alerta | `grounding.apply_grounding` |
| Re-OCR localizado (crop 2×, `psm 7`) | `grounding.reocr_confirm` |
| Validação determinística | `checks.py` (CPF/CNPJ, datas, cadeia dominial, área, numeração) |
| Revisão humana com evidência | `crops/` + `relatorio.html` |
| Confiança como fila | `conf_ocr < 65` entra em re-OCR e vira crop |
| Schema honesto (null permitido) | `schema_matricula.json` |

## 7. Limitações e leituras seguintes

- Grounding textual não resolve valores **derivados** (ex.: `area_ha`
  calculada) nem classificações (`imovel.tipo`) — esses ficam fora da
  checagem automática.
- `not_found` em campo sem bbox não gera crop: não há onde recortar.
- Ainda não medimos **acurácia** (só rastreabilidade): falta um gabarito
  rotulado para CER/WER e taxa de alucinação por campo.
- Próximas leituras úteis: LMDX completo, EditVeto, CLOCR-C (IJDAR 2025)
  e o relatório do olmOCR-Bench.
