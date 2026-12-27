# Data card: MediBot knowledge base

The machine-readable version is [`data/sources.yaml`](../data/sources.yaml).

## Selection criteria
1. **Publisher:** a public-health authority (WHO and its regional offices, a ministry
   of health, or a national health agency).
2. **Topic:** within the chronic-disease and prevention scope; since v2.3 also headaches,
   antibiotics and the safe use of medicines.
3. **Format:** a PDF with extractable text, not a scanned image.
4. **Access:** freely downloadable from the publisher.
5. **Languages:** at least one document in each of Arabic, French and English.

## Documents

| id | Title | Publisher | Year | Lang | Audience | Pages | Chunks |
|---|---|---|---|---|---|---|---|
| ma-hta-complications | La prévention des complications chez les patients souffrant d'hypertension artérielle | Ministère de la Santé et de la Protection Sociale (Maroc) | 2020 | fr | professional | 28 | 43 |
| ma-risque-cv | Guide d'évaluation et de prise en charge du risque cardiovasculaire | Ministère de la Santé et de la Protection Sociale (Maroc) | 2019 | fr | professional | 84 | 194 |
| ma-nutrition-guide | Guide de nutrition à l'usage des professionnels de santé | Ministère de la Santé et de la Protection Sociale (Maroc) | 2012 | fr | professional | 142 | 363 |
| who-healthy-diet | Healthy diet — Fact sheet N°394 | World Health Organization | 2018 | en | public | 6 | 28 |
| who-physical-activity | WHO guidelines on physical activity and sedentary behaviour: at a glance | World Health Organization | 2020 | en | public | 24 | 73 |
| emro-healthy-diet | Promoting a healthy diet for the WHO Eastern Mediterranean Region | WHO Regional Office for the Eastern Mediterranean | 2011 | en | public | 46 | 109 |
| sa-type2-diabetes | Type 2 Diabetes | Ministry of Health (Saudi Arabia) | n.d. | en | public | 2 | 2 |
| sa-hypertension-ar | ارتفاع ضغط الدم | Ministry of Health (Saudi Arabia) | n.d. | ar | public | 7 | 9 |
| sa-hypertension | Hypertension | Ministry of Health (Saudi Arabia) | n.d. | ar | public | 9 | 7 |
| hse-diabetes-eating-ar | التغذية الصحية لمرضى السكري من النوع الثاني | Health Service Executive (Ireland) | n.d. | ar | public | 36 | 63 |
| hse-diabetes-prevention | Diabetes Prevention: A Guide to Healthy Living | Health Service Executive (Ireland) | 2024 | en | public | 32 | 40 |
| has-diabete-parcours | Parcours de soins du patient adulte vivant avec un diabète de type 2 | Haute Autorité de Santé (France) | 2025 | fr | professional | 113 | 476 |
| has-obesity-pathway | Care pathway guide: overweight and obesity in adults (summary) | Haute Autorité de Santé (France) | 2023 | en | professional | 35 | 183 |
| has-asthma-followup | Follow-up of asthmatic adults and adolescents (guidelines) | ANAES / Haute Autorité de Santé (France) | 2004 | en | professional | 20 | 66 |
| sa-headaches | Headaches | Ministry of Health (Saudi Arabia) | 2019 | en | public | 2 | 5 |
| sa-migraine | Migraine | Ministry of Health (Saudi Arabia) | 2019 | en | public | 5 | 16 |
| emro-amr-explained | Antimicrobial resistance explained | WHO Regional Office for the Eastern Mediterranean | 2023 | en | public | 4 | 12 |
| emro-amr-explained-fr | La résistance aux antimicrobiens expliquée | Bureau régional de l'OMS pour la Méditerranée orientale | 2023 | fr | public | 4 | 14 |
| hse-treat-rti | Treat your Respiratory Tract Infection | Health Service Executive (Ireland) | 2025 | en | public | 2 | 13 |
| who-5-moments-medication | 5 Moments for Medication Safety | World Health Organization | 2019 | en | public | 1 | 7 |

The table above has 20 documents, 602 pages and 2,073 passages (the chunk counts of the
first 14 rows predate v2.2's section-aware chunking). Rebuilding
writes exact counts to `data/processed/ingestion_report.json`. The full titles, years,
URLs and licences are in the manifest.

**Balance:** 3 documents (52 pages) in Arabic, 5 in French and 12 in English. Arabic
questions often have to be answered from French or English documents, which is why
a multilingual embedding model, an English search query for FR/AR questions, and
cross-lingual evaluation matter.

**Downloaded but not indexed:** the Arabic edition of *Antimicrobial resistance
explained* (WHO EMRO). Its font maps ligatures in reverse ("امليكروبات" for
"الميكروبات") and moves the figures; this cannot be repaired safely after extraction,
so Arabic questions on the topic are answered from the EN/FR editions.

## Processing
1. **Extraction:** PyMuPDF, page by page. Page numbers are kept for citations.
2. **Unicode NFKC normalisation:**
   - Two Arabic PDFs store their text as *presentation forms* (U+FExx glyphs).
     NFKC turns them back into normal letters.
   - It also turns Latin ligatures (ﬁ, ﬀ) back into letters.
   - Private-use bullet glyphs are removed.
3. **Visual-order fix:** `hse-diabetes-eating-ar` stores each Arabic line with its
   words in reverse order. The manifest flag `text_fixes: [reverse_rtl_lines]` restores
   reading order. Known residue: a few lam-alef ligatures inside words still read "ال"
   where "لا" is meant.
4. **Cleaning:**
   - Lines repeated on more than half the pages (running headers and footers) are removed.
   - Page numbers, table-of-contents leader lines and bare URLs are dropped.
   - Words hyphenated across lines are re-joined.
5. **Chunking:**
   - Paragraph and sentence-aware, at most 900 characters, with 150 characters of overlap.
   - A chunk never crosses a page boundary.
   - Fragments under 80 characters are dropped.

## Known limitations
- Most of the French content and part of the English content is written for
  **professionals**. MediBot's prompt asks for plain-language answers, but the
  wording of the sources may still show through.
- `sa-hypertension` is mostly images: only about 2,500 characters of text could be extracted.
- The corpus is a snapshot. Guidelines change, so check the publication year in
  the manifest.
- **Licences:** the PDFs are **not redistributed** in this repository.
  `scripts/download_corpus.py` fetches all 20 from the publishers' own sites. The public demo
  does the same on its first start (`docs/deployment.md`).
