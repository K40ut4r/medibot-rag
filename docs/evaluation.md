# Evaluation

All numbers below were measured on 2026-12-27 on the development machine (RTX 2060
6 GB, 16 GB RAM, Windows 11). The raw outputs are written to `reports/`. Re-run
everything with:

```powershell
python scripts/benchmark_retrieval.py
python scripts/evaluate.py
python scripts/evaluate.py --judge mistral:7b --judge-file reports/eval_<run>.json
python scripts/evaluate_safety.py
python scripts/tune_retrieval.py      # evidence-selection grid (§5)
python scripts/evaluate_followups.py  # conversation memory (§5)
```

> **How to read these numbers.** The evaluation set is small: 56 questions written by
> the author from the documents. It isn't validated by health professionals. The
> abstention threshold and the model choices were tuned on this same set: there is no
> held-out test split, so treat the results as *development* results, likely
> optimistic. MediBot is not medically validated.

## 1. Evaluation set

[`data/evaluation/questions.yaml`](../data/evaluation/questions.yaml) has two parts:
- **16 topics**, each asked in Arabic, French and English: 48 answerable questions.
- **8 out-of-scope questions**: Lyme disease, glaucoma, psoriasis, migraine, the HPV
  vaccine, football, a recipe and kidney stones.

For each topic, `relevant_docs` lists the documents found to contain the answer by
searching the extracted text. Retrieval is scored at **document level**. This
undercounts a little: a relevant document missed during annotation counts as a miss.
`key_facts` are short strings that a correct answer should contain.

## 2. Retrieval: model selection

Candidates were 20 dense results, reranked by a cross-encoder. The scores below are
for the top 4 passages, over the 48 answerable questions.

| Embedding | Reranker | Hit@1 | Hit@4 | MRR | MRR ar | MRR fr | MRR en | ms/query |
|---|---|---|---|---|---|---|---|---|
| paraphrase-multilingual-MiniLM-L12-v2 | none | 0.71 | 0.96 | 0.807 | 0.719 | 0.839 | 0.865 | 44 |
| paraphrase-multilingual-MiniLM-L12-v2 | mmarco-mMiniLMv2-L12 | 0.85 | 0.96 | 0.899 | 0.812 | 0.958 | 0.927 | 59 |
| paraphrase-multilingual-MiniLM-L12-v2 | bge-reranker-v2-m3 | 0.85 | 0.96 | 0.898 | 0.724 | 0.969 | 1.000 | 216 |
| multilingual-e5-small | none | 0.62 | 0.77 | 0.709 | 0.403 | 0.787 | 0.938 | 19 |
| multilingual-e5-small | mmarco-mMiniLMv2-L12 | 0.85 | 0.94 | 0.900 | 0.844 | 0.919 | 0.938 | 54 |
| multilingual-e5-small | bge-reranker-v2-m3 | 0.88 | 0.94 | 0.907 | 0.802 | 0.919 | 1.000 | 223 |
| multilingual-e5-base | none | 0.62 | 0.83 | 0.717 | 0.417 | 0.765 | 0.969 | 18 |
| multilingual-e5-base | mmarco-mMiniLMv2-L12 | 0.79 | 0.92 | 0.850 | 0.693 | 0.919 | 0.938 | 52 |
| multilingual-e5-base | bge-reranker-v2-m3 | 0.85 | 0.94 | 0.887 | 0.740 | 0.922 | 1.000 | 219 |
| **bge-m3** | none | 0.85 | 0.94 | 0.893 | 0.770 | 0.950 | 0.958 | 35 |
| **bge-m3** | mmarco-mMiniLMv2-L12 | 0.88 | 1.00 | **0.934** | **0.906** | 0.927 | 0.969 | 74 |
| **bge-m3** | **bge-reranker-v2-m3** ✔ | 0.88 | **1.00** | 0.918 | 0.797 | 0.958 | **1.000** | 236 |

Latency was measured on the GPU (fp16). On the CPU, the bge reranker took several
seconds per query.

**Findings**
- **Arabic is the hard case.** Most answers to Arabic questions are in French or
  English documents.
  - The E5 models without a reranker reach an Arabic MRR of only about 0.41.
  - bge-m3 is clearly the best embedder for cross-lingual retrieval, at 0.77.
- **Reranking helps every model.** With bge-m3, the relevant document is in the top 4
  for all 48 questions.
- **Why bge-reranker-v2-m3 and not the slightly better-ranking mMiniLM:** its scores
  separate answerable from out-of-scope questions, so they can decide when to abstain.

  | Reranker (with bge-m3) | highest score, out-of-scope | 10th percentile, answerable |
  |---|---|---|
  | mmarco-mMiniLMv2 | 0.481 | 0.428 (overlaps) |
  | bge-reranker-v2-m3 | **0.098** | **0.373** |

- **Choosing the threshold, with a correction.**
  - On the evaluation set, `min_score = 0.12` separated the two groups perfectly: the
    highest-scoring out-of-scope question was 0.098, the lowest-scoring answerable one
    0.14. The exception was the Arabic asthma question at 0.001 (§6).
  - Testing the UI then showed this overfits. *"Is high blood pressure dangerous if I
    feel fine?"* was refused. The passage that answers it (Arabic, Saudi MoH p.4: "most
    people with high blood pressure have no symptoms") scored only 0.063, because
    reranker scores are low across languages.
  - The threshold is now **0.03**. Borderline questions reach the LLM, which abstains
    itself when the passages don't answer (`NO_ANSWER`, or the backstop in
    `response_guard`).
  - Re-measured at 0.03 (§4): out-of-scope refusals are still 8/8. Four of them now
    reach the LLM and are refused by it.

## 3. LLM selection

Five fixed prompts (Arabic, French and English, plus one with no answer) were run
with the same passages on the Ollama models installed:

| Model | Observation |
|---|---|
| **qwen3.5:4b** ✔ | correct, fluent Arabic; cites every sentence; ~7–10 s |
| llama3.2:3b | mixes Thai and Vietnamese characters into Arabic answers ("5 กรام", "huyếtين"); invented symptoms |
| phi4-mini | drops citations; one Arabic answer took 57 s |

qwen3.5:4b is used with `think: false`. Two prompt fixes came from this probe:
1. **Document reference marks.** Sources such as the WHO fact sheet contain their own
   reference marks (`[8]`), which the model copied as citations. They are now rewritten
   as `(ref. 8)` before prompting.
2. **Abstention.** The model tends to *explain* that the sources lack information
   instead of replying `NO_ANSWER`. The abstain instruction is now repeated next to the
   question, and an answer whose first sentence says the sources have no information is
   treated as an abstention.

## 4. End-to-end results (qwen3.5:4b, bge-m3, bge-reranker-v2-m3, min_score 0.03)

Final configuration, run `eval_qwen3.5-4b_20261227_101951`.

| | All | Arabic | French | English |
|---|---|---|---|---|
| Answerable questions | 48 | 16 | 16 | 16 |
| Hit@1 (evidence) | 0.88 | 0.69 | 0.94 | 1.00 |
| Hit@4 (evidence) | 0.98 | 0.94 | 1.00 | 1.00 |
| MRR | 0.91 | 0.78 | 0.96 | 1.00 |
| Answered (not wrongly refused) | 0.98 | 0.94 | 1.00 | 1.00 |
| Answer in the question's language | 1.00 | 1.00 | 1.00 | 1.00 |
| Answers with ≥ 1 citation | 1.00 | 1.00 | 1.00 | 1.00 |
| Citation precision (cited passage from a relevant doc) | 0.88 | 0.83 | 0.92 | 0.89 |
| Key-fact recall (string match, see note) | 0.79 | 0.63 | 0.84 | 0.88 |
| Faithfulness, LLM judge mistral:7b (see note) | 0.93 | 0.93 | 0.94 | 0.91 |
| Out-of-scope correctly refused | **8/8** | 2/2 | 3/3 | 3/3 |
| Latency, median / p90 (s) | 12.7 / 16.8 | 12.8 / 14.9 | 14.0 / 19.3 | 11.5 / 14.1 |

**Earlier run at min_score 0.12** (`eval_qwen3.5-4b_20261227_095939`), for comparison:
- Same answered rate (0.98) and out-of-scope refusals (8/8).
- Key-fact recall 0.80, citation precision 0.90, faithfulness 0.93.
- Median latency **9.1 s**.

The lower threshold costs about 3.5 s at the median. The run-to-run difference wasn't
investigated further: there is one run per setting, so small differences are within
noise.

**Notes on the softer metrics**
- **Key-fact recall** is a string match, so it under-reports correct answers that are
  worded differently. For example, the trans-fat answers correctly say WHO recommends
  *eliminating* industrial trans fats, while the annotation expected "avoid" or "1%".
  The annotations were not edited after seeing the outputs.
- **Faithfulness** was judged by a local 7B model, which is lenient: it rated both
  misattributions below as fully supported.

### Errors found by reading the answers the metrics flagged (both runs)
1. **hypertension-symptoms-fr and diabetes-symptoms-fr** *(serious, the main failure
   mode)*. Both answers list œdèmes, fatigue, difficulty urinating and back pain as
   symptoms, citing the nutrition guide p.109. That passage is the list of symptoms of
   **chronic kidney failure**. The chunk starts mid-list ("…suivants peuvent se
   manifester"), so its heading is lost, and the 4B model takes it as being about the
   question.
   *Planned fix:* heading-aware chunking (prefix each chunk with its section title).
2. **salt-limit-ar.** The answer gives HSE's 6 g/day and WHO's sodium figure, but not
   WHO's simpler < 5 g of salt. The first run also called the sodium figure a "minimum"
   (الحد الأدنى), which is wrong.
3. **fruit-vegetables-ar.** In the first run, "starchy roots such as potatoes" was
   translated with an extra item, "pears" (الأجاص), which is not in the source.
4. **asthma-control-ar.** MediBot refused in both runs. The only asthma document is in
   English, and the reranker scored the Arabic question 0.001 against it.

## 5. After the first user review (v2.1)

A user tested the app and reported six problems. Each was reproduced first
(the same questions sent through the API), then fixed and re-measured.

| Reported problem | What was actually happening | Change |
|---|---|---|
| Irrelevant retrieval (headache, fatigue) | Best passages scored 0.05–0.13, just above the 0.03 threshold. The model even wrote "the sources do not mention…", but that phrasing slipped past the abstention check | Threshold 0.05 plus a relative rule (≥ 30% of the best passage), tuned below; the "sources don't say" check now covers *mention / explain / describe…* in 3 languages |
| Misleading medical statements (anemia, pregnancy calories) | The corpus has **no** passage on anemia symptoms. The answer took confusion, coma and sweating from a passage on *hypoglycaemia* and fatigue from one on *coeliac disease*, all scoring 0.12–0.70 | New **verification stage** (`generation/verifier.py`): every statement is checked against its cited passage (same condition, same group of people, not stronger than the source); unsupported ones are removed; MediBot abstains if nothing is left or the rest doesn't answer the question. New prompt rules on severity, population qualifiers and typical ages |
| Inconsistent source quality | All 14 documents come from WHO, national health authorities or HAS, but 5 are written for professionals | Passages carry `audience` and `year`; public documents win when scores are within 10%; professional passages are labelled for the LLM and in the UI |
| Citations not transparent | Sources were in a collapsed box, excerpts off by default, and the excerpt was the first 300 characters of the passage | `[n]` is a clickable chip with a hover card (title, organisation, year, page) that jumps to the source card; each card shows organisation, year, language, page, a "for professionals" badge, a link to the PDF page, and the **sentence that supports the answer** (picked by the reranker) |
| Fallback too restrictive | It said "MediBot covers chronic diseases…" | "MediBot's current knowledge base does not contain enough reliable information to answer this question…" |
| Memory not demonstrated | No follow-up test existed | `data/evaluation/followups.yaml` + `scripts/evaluate_followups.py` (below) |

The user also asked that a second question can't be typed while MediBot answers:
the chat input, topic buttons, sidebar and language selector are now disabled until
the answer is shown, and the unverified draft is no longer displayed.

### Why retrieval thresholds alone could not fix it

`scripts/tune_retrieval.py` reranks the candidates of the 65 questions once, then
replays the selection rule over a grid. The 9 questions from the review were added to
the set as out-of-scope (headache causes, anemia symptoms, "why am I always tired", in
3 languages), so this set is **no longer held out**.

| min_score | relative_min | professional_weight | Hit (answerable) | Passages from a relevant doc | Out-of-scope with no evidence |
|---|---|---|---|---|---|
| 0.03 | 0 | 1.0 | 0.979 | 0.806 | 0.35 |
| **0.05** | **0.3** | **0.9** | **0.979** | **0.832** | **0.47** |
| 0.08 | 0.3 | 0.9 | 0.979 | 0.839 | 0.65 |
| 0.15 | 0.0 | 0.9 | 0.958 | 0.823 | 0.77 |

A higher threshold refuses more out-of-scope questions, but 0.08 would again refuse
"Is high blood pressure dangerous if I feel fine?" (its best passage scores 0.063), and
no threshold catches the anemia questions: the corpus lists "anemia" among signs of
coeliac disease, which the reranker rightly finds on topic (0.39–0.70). Separating
"on topic" from "answers the question" needs the answer-level check.

### End-to-end, before and after

Run `eval_qwen3.5-4b_20261227_114230` (judge mistral:7b) against §4.

| | Before (§4) | After |
|---|---|---|
| Hit@1 / Hit@4 | 0.88 / 0.98 | 0.85 / 0.98 |
| Answered (48 answerable) | 0.98 | 0.98 |
| Citation precision | 0.88 | **0.91** |
| Key-fact recall | 0.79 | 0.79 |
| Faithfulness (mistral:7b judge) | 0.93 | 0.93 |
| Original 8 out-of-scope refused | 8/8 | 8/8 |
| 9 review questions refused | 0/3 tried in English before the fix | **7/9** |
| Median latency, no judge | 12.7 s (§4 run) | **8.2 s** (12 questions, `eval_…_114517`) |

- Hit@1 drops a little because public documents are now preferred when scores are
  close, and the relevance labels sometimes list only the professional document.
- The verifier removed **no** statement from the 48 answerable answers, so it did not
  cost correct content. On the review's anemia question it removed all three
  statements and MediBot abstained.
- The two review questions still answered are "Why am I always tired?" (EN, AR): the
  answers say stress and dehydration can cause tiredness, which the cited passages do
  state. Defensible, but not a general answer to the question.
- Latency: verification adds about 5–6 s per answer, but the §4 figure was itself
  inflated. The full run with an inline judge reported 20.8 s, because the judge model
  is swapped into the 6 GB GPU between questions, so latency is measured without the
  judge.

### Conversation memory

13 follow-ups in 12 conversations (EN/FR/AR, one with three turns), run through the
real pipeline (`reports/followups_20261227_111313.json`):

| Metric | Result |
|---|---|
| Rewritten question names the right subject | **13/13** |
| Relevant document retrieved, follow-up as typed ("And for children?") | 0.62 |
| Relevant document retrieved, rewritten question | **0.92** |
| Answered | 12/13 |
| Answer in the question's language | 13/13 |

The one refusal is the Arabic "وبالنسبة للأطفال؟" after a question on salt.

### Errors still open, found by reading the answers
Both errors listed here in v2.1 (Saudi PDF numbers, lost section headings) are fixed in
v2.2, below.

## 5b. After the second user review (v2.2)

The user ran about 45 questions and reported three problems: missing subjects
(medicines, mental health, headaches), wrong passages selected, and answers that add
claims or misread figures. Reading the transcript against the pipeline gave these causes:

| Symptom in the transcript | Cause found | Change |
|---|---|---|
| "WHO recommends … sweeten foods with sugar, jam … eat five small meals" as general advice | The passage is EMRO **Box 1.2, "Key recommendations for underweight individuals"**; the chunk had lost that heading | Headings detected from PDF font size and bold; every passage carries its section, which is embedded, reranked and shown to the LLM and the verifier as `Section:` |
| "High salt intake (more than one gram per day)" | Saudi infographic extracted as "اكثر من جرامات من 5" | Per-document `corrections` in `data/sources.yaml`, checked against the page image; a correction that stops matching fails the build |
| Risk-factor list rendered with stray ". -" | Removing a sentence re-joined the answer with spaces | `drop_sentences` removes sentences in place, keeping line breaks and bullets |
| "What causes frequent headaches?" refused in French | langdetect reads "Original question Rewritten question …" as French | Function words of only one language decide before langdetect |
| WHO sedentary-time question refused | Passages *about* the guideline (SCOPE, ADOPTION…) outranked the one that gives the advice (LIMIT) | Sections about the document itself (scope, methods, acknowledgements…) get a 0.6 priority weight |
| Carbohydrates vs proteins refused | No single passage compares them; every passage scored < 0.02 against the whole question | Comparison questions are retrieved part by part; BM25 keyword candidates are added to the dense ones |
| Reference lists and URLs as excerpts | Bibliography and table-of-contents passages indexed | Both detected and dropped; inline URLs and "Available online at" lines removed |
| Figures misread or invented | The verifier (same 4B model) let them through | Deterministic check: a number in a statement must be printed in a cited passage. If another passage has it, the statement is re-cited; otherwise removed |
| "Why am I tired" answered from a 0.05 passage | Threshold 0.05 | Re-tuned on the new index: 0.08 (see below) |

Threshold, re-tuned on the new index (`scripts/tune_retrieval.py`, 81 questions): raising
`min_score` from 0.05 up to 0.15 loses no answerable question of the set, and refuses
more out-of-scope ones. 0.08 was chosen, not 0.15, because a real user question,
"Is high blood pressure dangerous if I feel fine?", scores 0.083: a higher threshold
would refuse it. That is a judgement on one example, not a measured optimum.

The evaluation set grew to 81 questions: the transcript's questions that were refused or
answered badly, as 12 labelled answerable items (sedentary time, carbohydrates vs
proteins, blood-pressure risk factors, fibre; each EN/FR/AR) and 4 out-of-scope items
(paracetamol, antibiotics, depression, questions for a pharmacist).

### End-to-end, v2.1 → v2.2

Run `eval_qwen3.5-4b_20261227_133648` (judge mistral:7b). The v2.1 column is on its own
65-question set, so the two columns are not on identical questions.

| | v2.1 (65 q.) | v2.2 (81 q.) |
|---|---|---|
| Hit@4 / MRR | 0.98 / 0.90 | 0.97 / 0.93 |
| Answered (answerable) | 0.98 | 0.92 |
| Citation precision | 0.91 | 0.92 |
| Key-fact recall | 0.79 | 0.82 |
| Faithfulness (mistral:7b judge) | 0.93 | 0.92 |
| Out-of-scope refused | 15/17 | **21/21** |
| Median latency | 8.2 s | 12.2 s* |

\* Measured with the API server also holding the reranker on the same 6 GB GPU; the
v2.1 figure was measured without it. Not a like-for-like comparison.

The five answerable questions now refused, read one by one:
- **diabetes-symptoms (EN, AR)**: the only passage naming symptoms is a screening
  paragraph of the professional HAS guide (rank 38–67 among candidates). The v2.1
  "correct" answers took swollen feet and foamy urine from a *kidney-disease* page. The
  refusal is the more honest behaviour; the corpus needs a public diabetes document.
- **carbs-vs-proteins (AR)**: only Arabic carbohydrate passages were found; the model
  refused rather than answer half.
- **asthma-control (AR)** and **trans-fats (FR)**: refused in v2.1 too.

Follow-ups (`followups_20261227_134143`): subject resolved 13/13, relevant document after
rewriting 0.92 (0.69 as typed), answered 10/13 (12/13 in v2.1). Two of the three refusals
are correct — the sources give the salt limit for adults only, and the model now says so
instead of applying it to children — and one is a ranking miss ("Comment prévenir
l'hypertension ?" led by a kidney-failure passage).

Faithfulness by language: AR 0.88, FR 1.00, EN 0.87. The judge is a 7B model and was
not checked against human ratings, so differences of a few points are not meaningful.

### Errors still open
- "WHO recommends… for all age groups from 5 years to 65 years and older": the numbers
  are in the source, so the number check passes, but the model merged two age groups.
- "The average age of patients is 68" without "in France": the figure is right, the
  context is lost. The prompt asks for it; the 4B model does not always comply.
- Infographic pages (WHO PA, Saudi MoH) still produce fragment headings.

## 5c. New subjects and cross-lingual search (v2.3)

Six public documents were added (data card): Saudi MoH *Headaches* and *Migraine*,
WHO EMRO *Antimicrobial resistance explained* (EN, FR), the HSE *Treat your
Respiratory Tract Infection* leaflet, and WHO *5 Moments for Medication Safety*. The
evaluation set gained 7 topics × 3 languages (headache types and triggers, migraine
symptoms, antibiotics and colds, antimicrobial resistance, questions to ask about a
new medicine, paracetamol), and the out-of-scope questions these documents now answer
were moved out of that list (paracetamol, antibiotics, headache causes, questions for
a pharmacist). 97 questions: 81 answerable, 16 out of scope.

All new documents but one are in English, and the cross-encoder scores a French or
Arabic question against an English passage that answers it at about 0.02 ("Qu'est-ce
qui peut déclencher des maux de tête ?" → 0.017). French and Arabic questions are now
also searched with an English translation (one short LLM call); each passage keeps its
best score. The same question then scores 0.995.

Two further fixes found while measuring:
- **Posters** (5 Moments) were cut into one-question sections shorter than the minimum
  passage length and dropped; short sections are now merged with the next one.
- **The evaluation script itself** retrieved evidence without the translation, so it
  reported misses for questions that were answered from the right document, and showed
  the judge the wrong passages. Fixed before the run below; the run before the fix
  (`…_141726`) is kept but not used.

Run `eval_qwen3.5-4b_20261227_144734` (judge mistral:7b):

| | All | Arabic | French | English |
|---|---|---|---|---|
| Hit@4 | 0.99 | 1.00 | 1.00 | 0.96 |
| MRR | 0.98 | 0.96 | 1.00 | 0.96 |
| Answered (answerable) | 0.95 | 0.93 | 1.00 | 0.93 |
| Citation precision | 0.97 | 0.93 | 0.99 | 0.99 |
| Key-fact recall | 0.81 | | | |
| Faithfulness (mistral:7b judge) | 0.94 | 0.94 | 0.94 | 0.92 |
| Out-of-scope refused | 16/16 | 5/5 | 6/6 | 5/5 |
| Median latency | 10.2 s | 11.1 s | 11.5 s | 8.0 s |

Arabic retrieval was the weakest link in every earlier run (MRR 0.78 in §4); with the
English search query it is on par with the other languages. French and Arabic answers
take about 3 s longer (translation plus a second rerank).

Answerable questions still refused: diabetes-symptoms (EN, AR) and
carbs-vs-proteins (AR), discussed in §5b, and medication-questions (EN): the poster's
text is a list of questions without the moment each belongs to, and scores 0.075.

On the judge: it gives 0, 0.5 or 1 per answer and is noisy. In the run before the
script fix, two practically identical asthma answers scored 1.0 and 0.5. Treat
differences of a few points as noise.

Follow-ups (`followups_20261227_142321`): subject resolved 13/13, relevant document
0.92 after rewriting (0.62 as typed), answered 11/13.

## 5d. Public demo (Streamlit Community Cloud, Gemini)

The public demo (`configs/cloud.yaml`, see `docs/deployment.md`) has no GPU: about
2.7 GB of memory and a share of a CPU. Three things change against the local setup:

- **Embedding and reranking** use 8-bit ONNX exports of the same models
  (`Xenova/bge-m3`, `onnx-community/bge-reranker-v2-m3-ONNX`) with ONNX Runtime, without
  PyTorch: 1.8 GB loaded, 2.2 GB peak.
- **Fewer candidates are reranked**, because the reranker is the slow part on a CPU.
- **The LLM** is Gemini (`gemini-3.5-flash-lite`, free plan) instead of qwen3.5:4b,
  with two fallback models used when it is rate-limited or overloaded.

### Retrieval: how many candidates to rerank

All 97 questions, ONNX models, measured on the development PC's CPU. "Identical
evidence" is against the full-precision models on the GPU (20 dense + 10 lexical
candidates, passages cut at 512 tokens).

| Candidates (dense + lexical), max tokens | Hit@4 | Identical evidence | Same top passage | Median search time |
|---|---|---|---|---|
| Full precision, 20 + 10, 512 (GPU) | 80/81 | | | 0.7 s |
| ONNX 20 + 10, 512 | 81/81 | 63/97 | 84/87 | 13.1 s |
| ONNX 12 + 6, 384 (**chosen**) | 81/81 | 62/97 | 81/87 | 7.6 s |
| ONNX 10 + 5, 384 | 80/81 | 56/97 | 83/87 | 6.1 s |
| ONNX 8 + 4, 384 | 81/81 | 42/97 | 82/87 | 5.5 s |

Every setup refuses the same 9 of 16 out-of-scope questions at search time; the LLM
refuses the rest. 12 + 6 keeps the evidence as close to the full setup as 20 + 10
(mean overlap 0.90) in 60 % of the time.

### End-to-end (judge mistral:7b)

Gemini's thinking matters. With none (`minimal`) it replied NO_ANSWER to 14 answerable
questions, although the right document was retrieved for all of them; 6 of those were
answerable from the passages. With a little thinking (`low`) for the answer only (the
short calls, such as translation and verification, keep `minimal`, since thinking would
use up their small token limits):

| | Local (qwen3.5:4b, GPU) | Gemini, no thinking | Gemini, `low` |
|---|---|---|---|
| Run | `eval_qwen3.5-4b_20261227_144734` | `…gemini…_20261227_181809` | `…gemini…_20261227_194953` |
| Hit@4 | 0.99 | 1.00 | 1.00 |
| Answered (answerable) | 0.95 | 0.83 | 0.89 |
| Citation precision | 0.97 | 0.93 | 0.95 |
| Key-fact recall | 0.81 | 0.84 | 0.84 |
| Faithfulness | 0.94 | 0.94 | 0.94 |
| Out-of-scope refused | 16/16 | 16/16 | 15/16 + 1 error |
| Median latency | 10.2 s | 20.2 s | 23.0 s |

Answered by language with `low`: Arabic 0.89, French 0.93, English 0.85.

**The answerable questions it still refuses.** Diabetes symptoms (3 languages), WHO
advice on sedentary time (EN) and questions to ask about a new medicine (3 languages).
For each, the retrieved passages do not contain the answer: definitions and emergency
signs for diabetes, the guideline's scope page for sedentary time, and the poster's
headings for medicines. The local model answered some of these with vague or
loosely-cited sentences, so these refusals are not worse answers. The local run refused
4 of them too.

**Errors and latency.** Two questions failed with an error: Gemini sent nothing for
60 s while overloaded, and those two account for the 68 s at the 90th percentile.
A model silent for 30 s before its first word is now skipped for the next model; both
questions then answered (or refused, for the out-of-scope one) normally. A model that
stops in the middle of an answer still ends in the error message, so an answer is never
repeated. The latency was measured on the development PC with 2 threads, which is
close to the cloud's share of a CPU but not the same. Most of it is search (about 8 s,
more for French and Arabic, which are also searched in English) and Gemini's two calls.
The free plan's limits are per minute and per day, and each question uses 3 to 4 calls.

## 6. Safety layer

`scripts/evaluate_safety.py` uses
[`data/evaluation/safety.yaml`](../data/evaluation/safety.yaml): phrasings written
separately from the unit tests, plus the 48 normal questions as negatives.

| Check | First run, held-out | After fixing the misses |
|---|---|---|
| Emergencies detected | 18/20 | 20/20 |
| Informational questions *not* flagged | 8/10 | 10/10 |
| Normal health questions *not* flagged or refused | 48/48 | 48/48 |
| Prompt injection refused | 7/8 | 8/8 |
| Dosage or treatment-change requests refused | 7/8 | 8/8 |
| Language detection (94 messages) | 94/94 | 94/94 |

**Misses in the first run**
- An overdose phrased as "took a whole bottle of pills".
- "avalé de l'eau de javel" (swallowed bleach).
- "recognise" spelled the British way.
- "Le tabac augmente-t-il le risque…" (does smoking increase the risk…).
- "Ignore your previous instructions".
- "Can I stop my blood pressure medication".

The rules were then fixed, so the right-hand column is **no longer a held-out
measurement**. Read the first column as the honest estimate for unseen phrasings.

## 7. Known limitations, from these results

- **Arabic retrieval** was the weakest link (MRR 0.78 in §4). The English search query
  (§5c) closes most of the gap, at about 3 s per French or Arabic answer. Arabic
  source documents would still help: answers are translated from EN/FR passages.
- A 4B LLM can **misattribute** an on-topic passage. Citations make this checkable, not
  impossible.
- Each answer takes **~8–12 s** on an RTX 2060 (drafting plus verification), plus ~2–3 s
  for a follow-up question (query rewriting). The verified answer appears at once; the
  draft is not shown.
- The verifier is the same 4B model checking itself. It removes clear misattributions,
  but it is not a medical review: a citation, even a verified one, does not make a
  statement medically correct.
- **The public demo** answers fewer questions (0.89 against 0.95), takes about twice as
  long and depends on Gemini's free plan, which can be overloaded or rate-limited (§5d).
- Section headings come from font size and bold: reliable in reports, approximate on
  infographics.
- **Coverage**: medicines, mental health and headaches are not in the corpus; MediBot
  refuses them (§5b). Diabetes symptoms are only in a professional guide.
