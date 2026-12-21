# Phase 2B audit: what the organizers have actually released for Sub-tracks 2b and 2c

Audit date: 22 December 2026. Sources:

- The organizer repository DataScienceUIBK/RETECO. Our vendored copy at `external/RETECO`, commit `069fd1bc88ae5f480f5e9c82986803624f295438`, was compared with upstream `HEAD` through the GitHub compare API on 22 December 2026, and the two are identical. The task website is built from that repository's `docs/`.
- The Hugging Face dataset at revision `c21e10ba8aa60eaa201f60fc4604364469c5ec17`. It is still the latest revision, last modified 24 September 2026.

Quotes come from `docs/task.html`, `docs/evaluation.html`, `docs/participate.html`, `docs/data.html` and `starter_kit/README.md` in that commit.

## 1. Fields provided for 2b and 2c

- **File:** `track2_recor/<domain>/benchmark_{train,dev}.json`.
- **Turn fields:** the data page lists the turn fields used by 2a/2b/2c as `turn_id, query, answer, conversation_history, gold_doc_ids`.
- **Additional fields in the file:** `subquestion_reasoning` and `subquestion_reasoning_metadata` are also present. The data page does not list them.
- **Policy, unchanged from Phase 1A:** we treat both `subquestion_reasoning` fields as privileged, because they are derived from gold. They are never used as model inputs.
- **2b input:** "Conversation + gold evidence. Organizer-provided supporting passages isolate answer generation from retrieval quality."
- **2c input:** "Conversation + corpus … without gold passages supplied to the system."
- **Size:** train has 496 conversations and 2,113 turns. Every train turn has at least one gold passage (median 1, maximum 12).
- **Missing gold passages:** two train gold ids are absent from the corpus, one in drones and one in medicalsciences. The loader drops them, and every turn still keeps at least one passage.

## 2. How gold evidence is represented

- Gold evidence is a list of document ids (`gold_doc_ids`). They resolve to passages in `documents.jsonl` (`doc_id`, `content`).
- The qrels repeat the same pairs as binary TREC judgments.
- **Evidence length per turn (train):** median 391 words, p90 about 1,960, p99 about 9,600, maximum about 16,000.
- **Passage length:** median 200 words, maximum 11,320.
- **Consequence:** a generator needs a context window of at least about 24k tokens, or the evidence must be compressed for the tail. Only 26 of 2,113 train turns have more than 8,000 evidence words.
- **Open question:** whether test-time 2b inputs will carry passage text or only ids. Either works with our loader.

## 3. Reference answers in the public data

- **Yes.** Every train and dev turn has an `answer`.
- **Length (train):** median 69 words, p90 88, maximum 130.
- The answers are conversational and read as if composed from the gold passages.
- **Use:** references are used only for evaluation and analysis, never as inference inputs.
- **Optional supervised fine-tuning:** the references could train a model only inside the conversation-level train folds.

## 4. Conversation-history fields that are permitted

- The official input is `conversation_history`. The task page describes the 2a, 2b and 2c inputs as "the dialogue history, current target turn".
- In the public data the history contains the previous turns' questions **and their reference answers**, as `Q: … A: …` text. The first turn is "No previous conversation."
- **Unresolved, carried over from Phases 1A–1D:**
  - whether test inputs carry the same history;
  - in particular, whether the history includes reference answers or the system's own earlier answers.
  - This matters even more for 2b and 2c, because coherence is judged against "the preceding dialogue".

## 5. Evaluation requirements

**2b**
- No retrieval score.
- "Five judge dimensions": correctness, completeness, relevance, conversational coherence and faithfulness.
- Each dimension is judged with "separate focused prompts and a fixed 1–5 Likert rubric".
- Each integer is normalized as `(score − 1) / 4` and "macro-averaged for reporting".
- ROUGE-L, METEOR and BERTScore are additional diagnostics.

**2c**
- The official ranking metric is turn-level nDCG@10, domain macro-averaged, the same as 2a.
- The five judge dimensions are reported alongside it.
- The evaluation page says: "No arbitrary composite. RETECO does not combine retrieval and generation into a single leaderboard number."

**Evidence boundary in 2c**
- Evaluation page: "Participants provide a ranking long enough to compute nDCG@10 and generate the answer using their top five retrieved passages."
- The task page says the output is "Up to five retrieved passage identifiers and a generated, evidence-grounded answer".
- These two statements disagree. We will submit a full ranking of at least 10 documents and generate from exactly the top 5, which satisfies both readings. We will ask the organizers.

**Judge**
- "The five prompts, rubric anchors, GPT-4o version, decoding settings, and output schema are frozen before the competition."
- **None of these have been released.**
- Judge outputs will be "spot-validated against independent human ratings on the SemEval test set".
- The RECOR pilot reports automatic scores within +0.14 to +0.35 of human ratings on the 1–5 scale.
- **Not specified:**
  - what the judge sees: reference answer, gold passages, history;
  - how scores are aggregated over turns and domains.

## 6. Submission examples and format checkers

- "Generation output is UTF-8 JSONL containing a target turn_id and answer. The competition-platform submission schema and sample submissions will be released before evaluation."
- `starter_kit/README.md`: "Neither tool evaluates generation." The format checker and scorer handle TREC runs only.
- There is **no official generation checker, no sample submission and no official generation scorer**.
- Our JSONL writer (`reteco.gen.write_answers`) is therefore **provisional**:
  - it writes `{"turn_id": "<conversation_id>_turn_<n>", "domain": …, "answer": …}`;
  - it will be converted to the platform schema once that is released.
- We do not invent an official schema.

## 7. Restrictions on models, services and evidence

- "Open-source models, proprietary models, and external model APIs are permitted when their use is clearly disclosed in the system description, subject to the final competition rules."
- "Use the organizer-provided document corpus for official retrieval. Do not replace or augment that corpus with an external retrieval collection for an official run."
- Gold labels must not be reconstructed, inferred or annotated by hand.
- Disclosure must cover models, APIs, prompts and external services. We keep model revisions, prompts, decoding settings and seeds.
- **Project restriction:** paid APIs are not used without the user's authorization. In particular, the official judge model (GPT-4o) has not been called.

## 8. Unresolved uncertainties, with how each is handled

| # | Uncertainty | Handling |
|---|---|---|
| U1 | Official judge prompts, rubric anchors and inputs are unreleased. | Local proxy judge built from the published dimension questions and normalization, clearly labelled **proxy**. It is validated on controlled perturbations and complemented by reference-free factuality checks. |
| U2 | The judge model is GPT-4o; no API spending is authorized. | Open-weight judges only. A small, costed GPT-4o calibration check is proposed for the user's decision, not run. |
| U3 | The generation submission schema is unreleased. | Provisional JSONL, converted when the schema is published. |
| U4 | Test-time history content (reference vs system answers). | Main setting uses the official history verbatim. A robustness check with questions-only history is planned. Organizer confirmation is still pending. |
| U5 | 2c ranking depth: "up to five" vs "long enough for nDCG@10". | Submit at least 10 (we use 100) and generate from the top 5. Ask the organizers. |
| U6 | Aggregation of judge scores over turns and domains. | Report the turn mean and the domain macro-average. |
| U7 | Whether test 2b inputs give passage text or ids. | The loader handles both. |
| U8 | Final rules (team limits, daily caps, hardware reporting). | "Will be published with the competition platform." |
