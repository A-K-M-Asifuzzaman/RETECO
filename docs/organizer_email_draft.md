# Draft — questions and a data-integrity note for the RETECO organizers

*Not sent. The user decides whether and how to send it, e.g. to abdelrahman.abdallah@uibk.ac.at, as the participate page suggests.*

---

**Subject:** RETECO v1.1 — document-ID label leakage in Track 2, topic-ID collisions, and test-input questions

Dear RETECO organizers,

Thank you for the v1.1 release and the starter kit; we reproduced all published BM25 numbers exactly. While preparing our system, we noticed a few points that may matter for the hidden-test phase. We are reporting them privately, as the data page asks.

1. **Document IDs reveal relevance in Track 2.**
   - **StackExchange-sourced domains** (drones, hardware, law, medicalsciences, politics): every gold passage ID has the form `<domain>_<conversation>_doc_<n>`, while the negatives are `<domain>_<conversation>_google_neg_<n>` or `…_neg_<n>`. A run could therefore be assembled from the IDs alone.
   - **BRIGHT-derived domains:** IDs carry the source-topic slug (e.g. `human_monogamy/…`), which is a weaker signal.
   - **Track 1:** IDs follow `<domain>/<8-hex>_<4-digit>.txt`, and a query's gold IDs often have consecutive suffixes.

   If the hidden-test passages follow the same naming, would you consider hashing the document IDs for the evaluation release? (We do not use IDs in any model input or feature.)
2. **Track 2 topic IDs collide across domains.** The BRIGHT-derived conversations are numbered from 0 in each domain, so for example `0_turn_1` occurs in six domains (1,605 unique topic IDs for 2,971 turns). How should submissions be namespaced: one file per domain, or a domain prefix?
3. **Aggregation.** The starter-kit tables macro-average over domains, the FAQ says "macro-averaged over topics", and the evaluation page describes averaging 1b steps within a query first. Which one determines the leaderboard ranking?
4. **Test-input fields.**
   - Track 2: will the hidden-test turns include `conversation_history` (with previous answers), `subquestion_reasoning` or its metadata?
   - Track 1: will 1a provide only the query text, and 1b the query plus supplied steps? Or will `query_guidance`-style metadata be included?
5. **Test corpus.** Will hidden-test passages be appended to the released domain corpora, or distributed as a separate collection?
6. **Ties.** The official scorer orders by the score column (`pytrec_eval`). Should participants assume ties are broken by `pytrec_eval`'s doc-ID rule, or by the rank column?

Best regards,
[names, affiliation]
