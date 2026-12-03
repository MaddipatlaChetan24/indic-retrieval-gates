"""Baseline adaptive-retrieval methods. See NOTES.md.

Generation-time (queue pass "baseline:<name>", run(item, model, tok, retriever) -> dict):
    flare, dragin
Offline gates over saved results (called by analysis code, no queue job):
    single_estimator, global_conformal, llm_independent, adaptive_rag
"""
