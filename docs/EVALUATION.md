# Evaluation: what we measured and what we learned

This document records how the generation quality of the RAG system was evaluated, what the
numbers show, and the lessons that came out of it. The short version: **the first thing that
needed fixing was the ruler; after that, the two changes that mattered were sending whole articles
instead of chunks and using a model of at least ~4B parameters from a recent generation.**

## Setup

| Component | Choice |
|---|---|
| Retrieval | Hybrid (dense `BAAI/bge-base-en-v1.5` + BM25), chapter router (top 2 chapters), `top_k = 8`, article-aware chunks of ~180 tokens, preamble not indexed |
| Generator | Qwen2.5-Instruct (0.5B to 7B), Qwen3 (1.7B, 4B-Instruct-2507), Claude Haiku 5.5 via API |
| Datasets | `chatgpt_questopms` (v1) and `chatgpt_questopms_v2`, 100 questions each, stored in Langfuse |
| Retrieval metrics | `article_hit@8` (at least one expected article retrieved), `article_recall@8` |
| Generation metric | *Check Correctness*: LLM-as-a-judge comparing the answer with the reference answer. v1 judge scored 0 / 0.5 / 1; the v2 judge (section 6) scores the share of essential claims present, 0 to 1. Judged by `claude-haiku-5-5` unless stated |
| Runs | `eval/evaluate_generation.py` as Langfuse dataset experiments; Colab T4 (fp16 / bitsandbytes int4) and AWS CPU (llama.cpp GGUF Q4) |

## 1. The first dataset could not tell versions apart

On v1, every reasonable configuration landed around 0.4:

| Model | Prompt | Where | Correctness (v1) |
|---|---|---|---|
| Qwen 0.5B (Q4) | original | AWS CPU | 0.26 |
| Qwen 1.5B (fp16) | original | Colab | 0.42 |
| Qwen 3B (int4) | original | Colab | 0.40 |
| Qwen 1.5B (fp16) | revised | Colab | 0.39 |

Two things made these numbers hard to trust:

- **Judge noise.** Re-running the judge on the same runs moved averages by up to ±0.03. Generation
  is deterministic (greedy decoding), so this variation comes from the judge. Differences smaller
  than ~0.03 are not evidence of anything.
- **Vague references.** An audit of the 100 reference answers found that only **3** stated a
  concrete number or date, **47** used hedges ("subject to the applicable conditions",
  "related provisions"), and **7** were wrong (for example, attributing the Board's tasks to
  Article 65 instead of Article 66, or the notified body requirements to Article 28 instead of
  Article 31). Against a vague reference, a vague answer scores as well as a precise one.

## 2. Error analysis before changing anything

Filtering items with `article_recall = 1` and correctness 0 isolates failures where retrieval did
its job. **13 items failed in both the 1.5B and the 3B runs** with every expected article in the
context. Reading their traces showed three failure patterns:

| Pattern | Example |
|---|---|
| Wrong scope | Asked about fines for prohibited practices, the model quoted the EUR 1.5M ceiling for **Union institutions** (Article 100) instead of EUR 35M / 7 % (Article 99). The chunk with the amounts starts mid-article, so nothing in it says who the fine applies to. |
| Swapped actor | Article 50(4) says **deployers** must disclose AI-generated text on matters of public interest; the answer said providers, with "Deployers" written in the passage. |
| Unneeded refusal | Article 49 (registration) and Article 71 (EU database) were both retrieved; the model answered "Not covered in the provided material." |

None of these is a retrieval failure. They are failures to use the context.

## 3. A targeted prompt fixed hard cases but not the average

The prompt rules were rewritten to target those patterns: one claim per short sentence ending with
its article, keep the actor exactly as written, say which article applies to whom when passages
disagree, and refuse only when no passage is relevant.

| Run (1.5B) | Prompt | Hard 13 | Full 100 (v1) |
|---|---|---|---|
| baseline | original | 0.08 | 0.42 |
| revised | revised | **0.31** | 0.39 |

The rerun of the original prompt on the 13 items is what makes this readable: it scored 0.08, not
0, which measures how much "improvement" a rerun produces on its own. The revised prompt fixed real
cases (+0.23 over that), but **on the full set it regressed elsewhere by about as much**. A subset
of failures is good for fast iteration; it cannot show regressions.

## 4. Rebuilding the reference answers (v2)

The same 100 questions were kept and every reference answer was rewritten from the text of
Regulation (EU) 2024/1689:

- material facts stated: amounts, deadlines, application dates, thresholds, actors, conditions;
- the 7 factual errors corrected and article lists completed (38 items now expect more than one article);
- 6 items flagged `annex_dependent`, because their answer lives in annexes that are not indexed;
- every answer checked automatically: its key phrases and figures must appear in the cited articles;
- each item keeps a `change_note` and the id of the v1 item it replaces.

Answers with a concrete fact went from **3 to 44**. Scores drop on v2, as expected: the ruler is
stricter, the system is the same. **v1 and v2 numbers are not comparable.**

## 5. Results on v2 with the first judge

Retrieval is the same in every run: **hit@8 0.95, recall@8 0.85**. Passages are chunks of ~180 tokens.

| Model (Colab) | Original prompt | Revised prompt | Prompt effect |
|---|---|---|---|
| Qwen 0.5B (fp16) | 0.26 (3.2 s) | 0.30 (2.3 s) | +0.04 |
| Qwen 1.5B (fp16) | 0.32 (5.6 s) | 0.33 (4.5 s) | +0.01 |
| Qwen 7B (int4) | — | 0.36 (17.1 s) | |

Latency is the mean per item during the experiment run, not an end-to-end API latency.

Read at face value, this said that small models plateau around 0.3 and that a 7B model adds little.
**That conclusion was wrong: the plateau came from the judge**, as the next section shows. The prompt
result held up: the revised prompt barely changes quality but cuts latency by about 1 s, because
shorter answers decode faster.

## 6. Calibrating the judge

The first judge scored each answer as a whole (0 / 0.5 / 1) and treated every detail the reference
held as required. With the exhaustive v2 references (about 95 words on average), almost every
reasonable answer landed on 0.5, so all runs looked alike.

The v2 judge picks 1–4 essential claims from the reference, marks each PRESENT / PARTIAL / ABSENT,
scores the share present (PARTIAL counts half), accepts a citation to the right article even when
the paragraph is missing or formatted differently, and scores 0 on a contradiction. The same runs,
re-judged:

| Run (chunks) | Judge v1 (Haiku) | Judge v2 (Haiku) | Judge v2 (Sonnet 5.5) |
|---|---|---|---|
| 0.5B, original prompt | 0.26 | 0.33 | 0.27 |
| 0.5B, revised prompt | 0.30 | 0.37 | 0.31 |
| 1.5B, original prompt | 0.32 | 0.44 | 0.44 |
| 1.5B, revised prompt | 0.33 | 0.47 | 0.43 |
| 7B int4, revised prompt | 0.36 | 0.48 | **0.55** |

With a calibrated judge, **model size matters** (about +0.12 per step under Sonnet). Sonnet spreads
runs the most and costs roughly 15 times more than Haiku per run (around US$1 against US$0.06,
an estimate), so Haiku v2 is used for day-to-day comparison and Sonnet to confirm.

Reading individual judge comments later showed the v2 judge still makes mistakes (section 10), but
it ranks runs consistently.

## 7. Changes to the pipeline

All rows: Qwen 1.5B fp16, revised prompt, judge v2 (Haiku unless stated).

| Change | Score | Notes |
|---|---|---|
| Baseline (chunks) | 0.47 | |
| Article title shown with each passage | 0.46 (Sonnet 0.43 → 0.50) | Haiku sees no change, Sonnet +0.07. Retrieval unchanged: the title is not embedded. Kept, since it costs nothing. |
| Cite only the article number (`cite` prompt) | 0.44 | No score change, as expected: the judge already ignored paragraph numbers. Removes invented paragraphs such as "53(c)". |
| **Whole articles, in text order** | **0.53** | +0.09, the largest pipeline gain. |

**Whole articles.** Retrieval works on chunks, but each retrieved chunk is replaced by the whole
article it belongs to, rebuilt from the index in text order, one passage per article. Two problems
motivated it, both visible in traces:

- **Articles arrived in pieces.** Article 57 (12 chunks) reached the model as 6 chunks; the
  paragraph that answered a question was often among the missing ones, and no model can use text
  it never receives.
- **Order was by score, not by text.** Passages arrived as 58(1), 58(2), 57(1), 57(9), 57(7)…: two
  articles interleaved and paragraphs shuffled. A small model leaned on the first passages and
  ignored Article 57(1), the main rule, which arrived third.

The median article is about 420 tokens, so for most questions whole articles give a prompt of
similar size to 8 chunks; long articles (Articles 3, 5, 26, 57, 60) make it larger.

## 8. A strong model sets the ceiling

Generating with Claude Haiku 5.5 through the API, same retrieval and prompt:

| Generator | Chunks | Whole articles |
|---|---|---|
| Qwen 1.5B | 0.44 | 0.53 (+0.09) |
| Claude Haiku 5.5 | 0.62 / 0.63 (two runs) | **0.78 (+0.15)** |

- Two identical Haiku runs scored 0.62 and 0.63: generation noise is small next to the gains.
- Whole articles help the strong model **more** than the small one. A strong model does not mind the
  order, so its gain comes from completeness: the chunked retrieval was regularly cutting out the
  part of the article that held the answer.
- Cost: US$0.09 per 100 questions with chunks, US$0.13 with whole articles; about 6 s per answer.
- Caveat: the judge is also Haiku, and judges tend to favour text written by their own model
  (self-preference). This can inflate 0.78; it affects both Haiku runs equally, so the +0.15 holds.

## 9. Model ladder

Same setup for every row: whole articles, `cite` prompt, Colab T4, judge v2 (Haiku).

| Model | Precision | Score | Latency |
|---|---|---|---|
| Qwen2.5 1.5B | fp16 | 0.53 | 6.2 s |
| Qwen3 1.7B (thinking off) | fp16 | 0.55 | 9.4 s |
| **Qwen3 4B Instruct-2507** | fp16 | **0.71** | 17.1 s |
| Claude Haiku 5.5 (API) | — | 0.78 | 5.9 s |

- **The jump is between 1.7B and 4B** (+0.16 in the same generation). Below ~4B, even a recent
  model does not handle conditional legal rules; at the 1.5–1.7B size, the newer generation adds
  almost nothing (+0.02).
- **Qwen3 4B gets within 0.07 of Haiku**, a gap that self-preference probably overstates. It fits a
  T4 in fp16, with no quantization and no cost per question.
- Latency here is measured with Hugging Face `transformers` while the experiment sends many
  questions to one GPU at once, so it includes queueing. Answers from the Qwen3 models are also
  longer. A serving engine such as vLLM, plus streaming, is the way to bring it down.
- Qwen2.5 7B was not run in this setup: in int8 it did not fit next to the whole-article context
  on a T4 (the attention step alone asked for 3 GB more).

## 10. Where the remaining errors are

In the Haiku + whole-articles run, among items scored 0, **only 2 had `article_recall = 1`**, and
both were errors of the ruler, not of the system:

- **Lost exponent in the PDF.** Article 51(2) sets the threshold at 10^25 FLOPs; text extraction
  drops the superscript and stores "1025". The model even pointed out the figure; the judge read it
  as a contradiction of the reference ("10^25") and scored 0.
- **Reference broader than the question.** Asked about AI systems that *interact with people*
  (Article 50(1)), the reference covered all of Article 50, including synthetic content and deep
  fakes; the answer covered 50(1), (3), (5) and (6). Fair score: about 0.6, not 0.

Every other zero had a retrieval gap. Two examples, both about dates:

| Question | Expected | What went wrong |
|---|---|---|
| Transitional rules for general-purpose AI models already on the market | Art. 111(3) | The router picked chapters I and V ("general-purpose AI models"); Article 111 is in the final provisions and never entered the search. |
| When the rules on prohibited practices apply | Art. 113 | The router did pick the final provisions, but Article 113 says "Chapters I and II shall apply from 2 February 2025" and never "prohibited practices". Article 111, which was retrieved, cites Article 113 explicitly. |

The strong model behaved well in both: it stated the passages did not cover the question instead of
inventing a date. Questions about *when* are a structural weak spot of routing by chapter: the
topic points to one chapter, the answer lives in the final provisions.

**Judge errors seen in individual items:**

- **Inferred contradiction.** An answer that quoted Article 58(2)(c) ("support … flexibility for
  national competent authorities to establish and operate their AI regulatory sandboxes") was scored
  0 because the judge read "flexibility" as contradicting the obligation in Article 57(1). The same
  sentence passed in another answer that stated 57(1) first.
- **Number formats** (10^25 / 1025) and **references broader than the question**, above.

A third version of the judge prompt addresses these: a contradiction counts only if the judge can
quote both conflicting sentences, the same number written differently is not an error, essential
claims come only from the part of the reference that answers the question, and a contradiction on a
non-essential detail costs 0.25 instead of the whole score. It has not been validated yet.

**Gaps in the references found along the way:** item 23 (sandboxes) should expect Article 58 as well
as 57; one item marked `annex_dependent` does not need the annex; one item needs Annex III to name
"point 1" (biometric systems).

## 11. What the models get wrong: two questions side by side

Same retrieval, same whole articles, same prompt.

**"When can a provider use internal control procedures for conformity assessment?"** (Article 43:
always for Annex III points 2–8; for point 1 only if harmonised standards or common specifications
were applied, otherwise Annex VII with a notified body)

| Model | Answer |
|---|---|
| Qwen2.5 1.5B | **Inverted the rule**: listed the cases that *require* a notified body as the cases that allow internal control |
| Qwen2.5 3B | Points 2–8 right, then extended internal control to point 1 without the condition |
| Qwen2.5 7B (int4) | Points 2–8 only: correct, incomplete |
| Qwen3 4B | Points 2–8 only: correct, incomplete |
| Claude Haiku 5.5 | Complete, with the condition and the Annex VII fallback |

**"How should a provider respond when a serious incident occurs?"** (Article 73: report within 15
days; 2 days for a widespread infringement; 10 days in the event of a death; incomplete initial
report allowed; investigate without altering the system)

| Model | Answer |
|---|---|
| Qwen2.5 1.5B | All three deadlines, but **dropped "in the event of a death"** from the 10-day rule, which then contradicts the 15-day rule |
| Qwen2.5 7B (int4), chunks | Used only the first two passages; the passage with the 2- and 10-day deadlines arrived seventh and was ignored |
| Qwen2.5 7B (int4), whole article | Stopped after paragraph 2 of Article 73 |
| Qwen3 4B, chunks and whole | Complete, in both modes |
| Claude Haiku 5.5 | Complete, plus Article 20 |

Three ways to fail, in order of model size: **getting the logic wrong** (1.5B, 3B), **reading only
the start of the context** (7B), and **stopping at the most direct sentence** (7B, Qwen3 4B on
conditional rules). Only the strongest model handled conditions and exceptions throughout.

One prompt idea was tested and dropped: asking the 1.5B model to quote the relevant sentences before
answering made it worse. It copied a long list from the wrong article, labelled it with the right
article number and fell into a repetition loop. Selecting the relevant sentence is the very skill
the small model lacks.

## Lessons

1. **Audit the ruler before trusting the reading.** A reference set generated by an LLM looked fine
   item by item and was too vague to separate versions. Count how many references contain checkable
   facts.
2. **Calibrate the judge, then distrust it anyway.** A judge that could not tell runs apart produced
   a false conclusion (a capacity plateau). After calibration, read the comments on zero scores:
   several were judge errors, not system errors.
3. **Never read an average before the evaluation has finished.** A partially scored run gave
   numbers that looked like a finding twice; complete scores told a different story.
4. **Measure noise; it sets the smallest effect you can claim.** About ±0.03 from the judge and about
   ±0.01 from regenerating with an API model.
5. **Change one variable at a time.** Comparing a CPU Q4 run with a GPU fp16 run, or two models with
   two prompts, mixes effects that cannot be separated afterwards. Comparing a 4B model with whole
   articles against a 7B model with chunks led to a wrong claim here ("generation beats size") until
   the 1.7B run corrected it.
6. **Isolate failures by stage.** `article_recall = 1` with a low score separates "the model misused
   the context" from "retrieval missed it". It is coarse: an article counts as retrieved even when
   the paragraph with the answer is not.
7. **Use a strong model to find the ceiling.** One cheap run with an API model showed where the
   pipeline limits any model and made the remaining errors readable: with a model that uses the
   context well, what is left is retrieval and the ruler.
8. **Fix what the data shows, not what one example suggests.** Single-question tests pointed in
   different directions; the full runs decided.
9. **Evaluation code needs CI too.** `evaluate_generation.py` silently broke when the inference
   backend was refactored (a required `model_name` argument was added) and went unnoticed for weeks,
   because nothing ran it.

## Caveats

- Scores from different judges, dataset versions or retrieval setups are not comparable. Within this
  document, compare rows of the same table.
- Colab runs use fp16 or bitsandbytes int4; production uses GGUF Q4 on CPU. Model choice is made in
  Colab; the production number has to be measured on the instance.
- The v2 references were rewritten with an LLM from the regulation text and checked
  automatically for phrase and figure presence, not reviewed by a lawyer. Section 10 lists gaps
  found since.
- The judge is a Claude model; Claude-generated answers may be favoured.
- Latencies are per item during experiment runs with many concurrent questions on one GPU.

## Next steps

- Validate the third judge prompt on the known cases, then re-score the main runs.
- Serve Qwen3 4B with vLLM and streaming, and measure latency outside the experiment runner.
- Decide the production model: Qwen3 4B on a small GPU instance or Claude Haiku through the API.
  The current AWS deployment still runs Qwen2.5 0.5B on CPU.
- Retrieval for questions about dates: follow cross-references between articles (Article 111 cites
  Article 113), or route to more chapters.
- Index the annexes (Annex III high-risk uses, Annex XIII systemic-risk criteria).
- Fix the 10^25 extraction with a PDF reader that keeps superscripts.
- Run retrieval and generation evaluation in CI as a quality gate.
