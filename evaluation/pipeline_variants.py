"""
Production Extractor Variant Runners for Ablation Studies.
Reuses SmartApply's actual `SkillDecomposedMatcher` pipeline directly—no dummy extractors.
"""

import re
import time


def run_complete_smartapply_pipeline(matcher, text: str, doc_type: str = "jd") -> tuple:
    """
    Variant C: Complete SmartApply production extraction pipeline:
      1. Structural JD segmentation (`_segment_jd_active_text` for JDs)
      2. Ensemble extraction (`_extract_skills`: JobBERT + Dictionary + Regex + `_is_valid_extracted_skill`)
      3. Stage-3 taxonomy normalization & artifact cleanup (`_normalize_skill_taxonomy`)
    Returns (sorted_skills_list, elapsed_ms).
    """
    if not text:
        return [], 0.0

    # Clear cache before timing so latency measures genuine model execution
    with matcher._ner_lock:
        matcher._skills_cache.clear()

    t0 = time.perf_counter()
    active_text = matcher._segment_jd_active_text(text) if doc_type == "jd" else text
    raw_skills = matcher._extract_skills(active_text)
    normalized = matcher._normalize_skill_taxonomy(raw_skills)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return sorted(normalized), elapsed_ms


def run_dictionary_regex_only(matcher, text: str, doc_type: str = "jd") -> tuple:
    """
    Variant A: Dictionary + Regex only baseline.
    Runs the exact production `matcher._extract_skills` implementation with
    `matcher.ner_pipeline` temporarily disabled inside a try/finally guard.
    """
    if not text:
        return [], 0.0

    with matcher._ner_lock:
        matcher._skills_cache.clear()

    orig_ner = matcher.ner_pipeline
    matcher.ner_pipeline = None
    try:
        t0 = time.perf_counter()
        skills = matcher._extract_skills(text)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        matcher.ner_pipeline = orig_ner

    return sorted(skills), elapsed_ms


def run_jobbert_only(matcher, text: str, doc_type: str = "jd") -> tuple:
    """
    Variant B: JobBERT NER-only baseline (without Dictionary, Regex, Normalization, or Filtering).
    Directly invokes `matcher.ner_pipeline` using the exact window chunking (1200 chars,
    150 overlap, batch_size=8) and subword merging from `SkillDecomposedMatcher._extract_skills`.
    """
    if not text:
        return [], 0.0
    if not matcher.ner_pipeline:
        raise RuntimeError("JobBERT NER pipeline is not initialized; cannot run Variant B.")

    t0 = time.perf_counter()
    chunk_size = 1200
    overlap = 150
    chunks = []
    n = len(text)
    start = 0
    while start < n:
        end = min(n, start + chunk_size)
        if end < n:
            split_at = max(
                text.rfind(" ", start + chunk_size // 2, end),
                text.rfind("\n", start + chunk_size // 2, end),
            )
            if split_at > start:
                end = split_at
        chunks.append(text[start:end])
        if end >= n:
            break
        next_start = max(start + 1, end - overlap)
        if next_start > 0 and not text[next_start - 1].isspace():
            candidates = [
                idx for idx in (text.find(" ", next_start, end), text.find("\n", next_start, end))
                if idx != -1
            ]
            if candidates:
                next_start = min(candidates) + 1
        start = next_start

    try:
        with matcher._ner_lock:
            batch_results = matcher.ner_pipeline(chunks, batch_size=8) if len(chunks) > 1 else [matcher.ner_pipeline(chunks[0])]
    except Exception as e:
        print(f"JobBERT-Only NER Error ({len(chunks)} chunks): {e}")
        batch_results = []

    deduped = {}
    for ner_results in batch_results:
        for entity in ner_results:
            group = entity.get("entity_group", entity.get("entity", ""))
            if "Skill" in group or "Knowledge" in group or group in ["B", "I", "B-Skill", "I-Skill"]:
                word = entity["word"].strip()
                word = re.sub(r"\s+", " ", word.replace("##", "")).strip(" ,.;:()[]{}\"'")
                if not word:
                    continue
                key = word.lower()
                if key not in deduped:
                    deduped[key] = word

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return sorted(deduped.values()), elapsed_ms
