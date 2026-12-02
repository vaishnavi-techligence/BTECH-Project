"""
Dataset loaders for Skill Extraction Ground-Truth Evaluation.
Enforces strict split isolation (test.json only; train/dev forbidden) to prevent leakage.
"""

import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CACHE_DIR = os.path.join(EVAL_DIR, "data_cache")
ANNOTATIONS_DIR = os.path.join(EVAL_DIR, "annotations")


@dataclass
class EvalDocument:
    """Normalized evaluation sample with verified ground-truth labels."""
    doc_id: str
    dataset: str
    doc_type: str  # "jd" or "resume"
    text: str
    gold_skills: List[str] = field(default_factory=list)
    core_skills: List[str] = field(default_factory=list)
    preferred_skills: List[str] = field(default_factory=list)
    domain: str = ""
    source: str = ""
    split: str = "test"


def extract_bio_spans(tokens: List[str], tags: List[str], tag_suffix: str = None) -> List[str]:
    """
    Reconstructs surface-form entity phrases from BIO sequences.
    If tag_suffix is specified (e.g. 'SKILL'), extracts only entities of that class.
    """
    spans = []
    current = []
    for tok, tag in zip(tokens, tags):
        if tag_suffix is not None:
            is_b = tag == f"B-{tag_suffix}"
            is_i = tag == f"I-{tag_suffix}"
        else:
            is_b = tag.startswith("B")
            is_i = tag.startswith("I")

        if is_b:
            if current:
                spans.append(" ".join(current).strip())
            current = [tok]
        elif is_i and current:
            current.append(tok)
        else:
            if current:
                spans.append(" ".join(current).strip())
                current = []
    if current:
        spans.append(" ".join(current).strip())
    return [s for s in spans if s]


def _dedupe_preserve_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        norm = item.strip()
        if not norm:
            continue
        key = norm.lower()
        if key not in seen:
            seen.add(key)
            out.append(norm)
    return out


def _assert_test_only_file(filepath: str) -> None:
    """Guards against accidental train/dev evaluation leakage."""
    base = os.path.basename(filepath).lower()
    if base != "test.json" or "train" in filepath.lower() or "dev" in filepath.lower():
        raise ValueError(f"Train/dev data leakage guard triggered for path: {filepath}")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Expected held-out test dataset not found at: {filepath}")


def load_skillspan_test(
    test_path: str = None,
    mode: str = "knowledge",
    include_empty_docs: bool = True,
) -> List[EvalDocument]:
    """
    Loads ONLY the held-out SkillSpan test.json split, grouped by job posting (`idx`).
    Schema: {'idx': int, 'tokens': list[str], 'tags_skill': BIO, 'tags_knowledge': BIO, 'source': str}
    mode:
      - 'knowledge': atomic technical/domain knowledge entities (`tags_knowledge`)
      - 'combined': union of `tags_knowledge` and `tags_skill`
      - 'skill': ability/action spans (`tags_skill`)
    """
    if test_path is None:
        test_path = os.path.join(DATA_CACHE_DIR, "skillspan", "test.json")
    _assert_test_only_file(test_path)

    if mode not in {"knowledge", "combined", "skill"}:
        raise ValueError(f"Unsupported SkillSpan mode: {mode}")

    grouped = defaultdict(lambda: {"sentences": [], "spans": [], "sources": set()})
    with open(test_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            doc_idx = row["idx"]
            tokens = row["tokens"]
            grouped[doc_idx]["sentences"].append(" ".join(tokens))
            grouped[doc_idx]["sources"].add(row.get("source", "unknown"))

            k_spans = extract_bio_spans(tokens, row["tags_knowledge"])
            s_spans = extract_bio_spans(tokens, row["tags_skill"])
            if mode == "knowledge":
                grouped[doc_idx]["spans"].extend(k_spans)
            elif mode == "skill":
                grouped[doc_idx]["spans"].extend(s_spans)
            else:
                grouped[doc_idx]["spans"].extend(k_spans + s_spans)

    docs = []
    for doc_idx in sorted(grouped.keys()):
        entry = grouped[doc_idx]
        gold = _dedupe_preserve_order(entry["spans"])
        if not include_empty_docs and not gold:
            continue
        docs.append(
            EvalDocument(
                doc_id=f"skillspan_test_doc_{doc_idx}",
                dataset=f"SkillSpan ({mode})",
                doc_type="jd",
                text="\n".join(entry["sentences"]),
                gold_skills=gold,
                domain=",".join(sorted(entry["sources"])),
                source=f"jjzha/skillspan:test.json#idx={doc_idx}",
                split="test",
            )
        )
    return docs


def load_green_test(
    test_path: str = None,
    target_tags: tuple = ("SKILL",),
    include_empty_docs: bool = True,
) -> List[EvalDocument]:
    """
    Loads ONLY the held-out Green test.json split (sentence-level task per README).
    Schema: {'idx': int, 'tokens': list[str], 'tags_skill': BIO, 'pos': list[str]}
    """
    if test_path is None:
        test_path = os.path.join(DATA_CACHE_DIR, "green", "test.json")
    _assert_test_only_file(test_path)

    docs = []
    with open(test_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            tokens = row["tokens"]
            tags = row["tags_skill"]
            spans = []
            for suffix in target_tags:
                spans.extend(extract_bio_spans(tokens, tags, tag_suffix=suffix))
            gold = _dedupe_preserve_order(spans)
            if not include_empty_docs and not gold:
                continue
            tag_label = "+".join(target_tags)
            docs.append(
                EvalDocument(
                    doc_id=f"green_test_sent_{row['idx']}",
                    dataset=f"Green ({tag_label})",
                    doc_type="jd",
                    text=" ".join(tokens),
                    gold_skills=gold,
                    domain="TotalJobs UK (multi-sector)",
                    source=f"jjzha/green:test.json#idx={row['idx']}",
                    split="test",
                )
            )
    return docs


def load_manual_annotations(json_path: str = None) -> List[EvalDocument]:
    """Loads and validates manually annotated resumes & JDs from the SmartApply project."""
    if json_path is None:
        json_path = os.path.join(ANNOTATIONS_DIR, "manual_ground_truth.json")
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Manual ground truth file missing: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    docs = []
    for item in data.get("documents", []):
        doc_type = item.get("doc_type", "").strip().lower()
        if doc_type not in {"resume", "jd"}:
            raise ValueError(f"Invalid doc_type in manual annotations: {doc_type}")
        gold = _dedupe_preserve_order(item.get("gold_skills", []))
        core = _dedupe_preserve_order(item.get("core_skills", []))
        pref = _dedupe_preserve_order(item.get("preferred_skills", []))
        if not item.get("text", "").strip() or not gold:
            raise ValueError(f"Document {item.get('doc_id')} missing text or gold_skills.")
        if doc_type == "jd":
            if set(s.lower() for s in core) | set(s.lower() for s in pref) != set(s.lower() for s in gold):
                raise ValueError(f"JD {item.get('doc_id')} core U preferred != gold_skills")

        docs.append(
            EvalDocument(
                doc_id=item["doc_id"],
                dataset="Project Manual Gold Standard",
                doc_type=doc_type,
                text=item["text"],
                gold_skills=gold,
                core_skills=core,
                preferred_skills=pref,
                domain=item.get("domain", ""),
                source=item.get("source", ""),
                split="manual_gold",
            )
        )
    return docs
