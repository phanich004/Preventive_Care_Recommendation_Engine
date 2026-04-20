# USPSTF-Style Preventive Screening Guidelines

Each file in this folder summarises a USPSTF preventive-screening recommendation for the
RAG pipeline in `engine/rag.py`. Content is **accurate but paraphrased** — written from
general clinical knowledge of USPSTF guidance, not copied verbatim from USPSTF PDFs.

For production use, replace these files with the original USPSTF documents (the RAG
pipeline treats each `.md` file as an opaque chunk source — no code changes required).

## Structure

Every file follows the same sections so retrieval stays consistent:

- **Screening** — canonical name matching `SCREENING_NAMES` in `recommender.py`
- **USPSTF Grade** — A, B, C, D, or I (insufficient evidence)
- **Population** — age range and demographic scope
- **Recommendation** — what the guideline says
- **Rationale** — why (evidence summary)
- **Risk Factors** — modifiers that expand or intensify screening
- **Screening Interval** — how often
- **Exclusions** — who should *not* be screened
