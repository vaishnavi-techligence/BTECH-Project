"""
Rigorous Skill Extraction & Core/Preferred Classification Metrics.
Computes:
  - Exact Set Precision, Recall, F1 (Micro & Macro)
  - Alias-Normalized Precision, Recall, F1 (using production matcher canonical_aliases & synonyms)
  - One-to-One Bipartite Semantic F1 (using production EmbeddingHandler + scipy.optimize.linear_sum_assignment)
  - Noise Leakage Rate (unmatched non-skill boilerplate, action verbs, headers, companies)
  - Core vs Preferred Classification Accuracy, Precision, Recall, F1
  - Latency statistics (mean, median, P95 in milliseconds)
"""

import re
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

GENERIC_NOISE_VERBS_AND_FILLER = {
    "skill", "skills", "experience", "experiences", "work", "working", "team", "teams",
    "role", "roles", "job", "jobs", "candidate", "candidates", "ability", "abilities",
    "strong", "good", "excellent", "proficient", "knowledge", "understanding", "years",
    "year", "time", "state", "ensure", "develop", "developing", "design", "designing",
    "build", "building", "implement", "implementing", "implementation", "collaborate",
    "collaborating", "contribute", "contributing", "support", "supporting", "deliver",
    "delivery", "delivering", "maintain", "maintaining", "manage", "managing", "create",
    "creating", "write", "writing", "analyze", "analyzing", "accelerate", "integrate",
    "integrating", "validate", "validating", "solve", "solving", "provide", "provides",
    "drive", "driving", "take", "taking", "learn", "learning", "explore", "exploring",
    "proactive", "solution", "solutions", "system", "systems", "product", "products",
    "service", "services", "application", "applications", "project", "projects",
    "business", "company", "organization", "enterprise", "client", "clients", "customer",
    "customers", "environment", "process", "processes", "standard", "standards", "policy",
    "policies", "issue", "issues", "bug", "bugs", "defect", "defects", "tool", "tools",
    "technology", "technologies", "framework", "frameworks", "platform", "platforms",
    "technical", "engineering", "engineer", "developer", "development", "software",
    "stack", "attention", "full", "typefull", "responsibilities", "requirements",
    "qualifications", "education", "degree", "bachelor", "master", "course", "cgpa",
    "gpa", "email", "mobile", "phone", "resume", "summary", "profile", "objective",
    "operations", "operating", "incident", "responder", "cyber", "intelligence",
}


def build_alias_normalizer(matcher=None) -> dict:
    """
    Constructs a bidirectional equivalence map from SmartApply's production
    `canonical_aliases` and `skill_synonyms` so equivalent spellings collapse identically.
    """
    alias_map = {}
    if matcher is not None:
        for k, v in getattr(matcher, "canonical_aliases", {}).items():
            alias_map[k.strip().lower()] = v.strip().lower()
            alias_map.setdefault(v.strip().lower(), v.strip().lower())

        # Map clear one-to-one spelling/acronym equivalents safely
        syn_groups = [
            ({"react", "reactjs", "react.js"}, "react"),
            ({"node.js", "nodejs"}, "node.js"),
            ({"next.js", "nextjs"}, "next.js"),
            ({"vue.js", "vuejs"}, "vue.js"),
            ({"express.js", "expressjs", "express"}, "express.js"),
            ({"postgres", "postgresql"}, "postgresql"),
            ({"k8s", "kubernetes"}, "kubernetes"),
            ({"js", "javascript"}, "javascript"),
            ({"ts", "typescript"}, "typescript"),
            ({"sklearn", "scikit learn", "scikit-learn"}, "scikit-learn"),
            ({"hugging face", "hugging-face", "huggingface"}, "huggingface"),
            ({"powerbi", "power bi"}, "power bi"),
            ({"gcp", "google cloud", "google cloud platform"}, "google cloud"),
            ({"aws", "amazon web services"}, "aws"),
            ({"rest", "restful", "rest api", "rest apis", "restful api", "restful apis"}, "rest api"),
            ({"ci/cd", "continuous integration", "continuous deployment"}, "ci/cd"),
            ({"ui/ux", "ui/ux design"}, "ui/ux"),
            ({"ml", "machine learning"}, "machine learning"),
            ({"ai", "artificial intelligence"}, "ai"),
            ({"nlp", "natural language processing"}, "nlp"),
            ({"rag", "retrieval augmented generation", "retrieval-augmented generation"}, "rag"),
            ({"llm", "llms", "large language model", "large language models"}, "llm"),
            ({"dsa", "data structures and algorithms"}, "dsa"),
            ({"oop", "object oriented programming", "object-oriented programming"}, "oop"),
            ({"html", "html5"}, "html"),
            ({"css", "css3"}, "css"),
            ({"api", "apis"}, "apis"),
            ({"database", "databases"}, "databases"),
            ({"micro-service", "microservices"}, "microservices"),
            ({"unit test", "unit tests", "unit testing"}, "unit testing"),
            ({"integration test", "integration tests", "integration testing"}, "integration testing"),
            ({"automated test", "automated tests", "automated testing"}, "automated testing"),
            ({"root-cause-analysis", "root cause analysis"}, "root cause analysis"),
            ({"agentic ai", "agentic workflows", "agentic systems", "agentic framework", "agentic frameworks"}, "agentic ai"),
            ({"vector db", "vector dbs", "vector database", "vector databases"}, "vector databases"),
            ({"web browser", "web browsers"}, "web browsers"),
            ({"enterprise network", "enterprise networks"}, "enterprise networks"),
            ({"operating system", "operating systems"}, "operating systems"),
            ({"github", "github actions"}, "github"),
        ]
        for group, canon in syn_groups:
            for item in group:
                alias_map[item] = canon
    return alias_map


def normalize_exact(term: str) -> str:
    return re.sub(r"\s+", " ", (term or "").strip().lower())


def normalize_alias(term: str, alias_map: dict) -> str:
    base = normalize_exact(term)
    if base in alias_map:
        return alias_map[base]
    stripped = re.sub(r"[.\-]+$", "", base)
    if stripped in alias_map:
        return alias_map[stripped]
    # Singularize safe English plurals ending in s (except c++, aws, css, sass, etc.)
    if len(base) > 4 and base.endswith("s") and not base.endswith(("ss", "us", "is", "js", "aws", "gcs")):
        cand = base[:-1]
        if cand in alias_map:
            return alias_map[cand]
    return base


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def _prf_macro_doc(pred_count: int, gold_count: int, tp: int) -> tuple:
    """
    Document-level P/R/F1 handling empty sets cleanly:
    If both pred and gold are empty -> P=1, R=1, F1=1;
    If one is empty -> P/R/F1 follow 0 for missing predictions/gold.
    """
    if pred_count == 0 and gold_count == 0:
        return 1.0, 1.0, 1.0
    p = tp / pred_count if pred_count > 0 else 0.0
    r = tp / gold_count if gold_count > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return p, r, f1


def one_to_one_semantic_match(
    unmatched_preds: list,
    unmatched_gold: list,
    emb_handler=None,
    threshold: float = 0.80,
) -> list:
    """
    Computes strict one-to-one bipartite assignment between unmatched predictions
    and unmatched gold terms using HuggingFace SentenceTransformer cosine similarity.
    Returns matched pairs [(pred, gold, similarity), ...].
    """
    if not unmatched_preds or not unmatched_gold or emb_handler is None:
        return []

    p_embs = np.asarray(emb_handler.encode_batch(unmatched_preds), dtype=np.float32)
    g_embs = np.asarray(emb_handler.encode_batch(unmatched_gold), dtype=np.float32)

    # Normalize defensively for cosine dot product
    p_norms = np.linalg.norm(p_embs, axis=1, keepdims=True)
    g_norms = np.linalg.norm(g_embs, axis=1, keepdims=True)
    p_norms[p_norms == 0] = 1.0
    g_norms[g_norms == 0] = 1.0
    sim_matrix = (p_embs / p_norms) @ (g_embs / g_norms).T

    # Optimal maximum-weight bipartite matching via Hungarian algorithm
    row_ind, col_ind = linear_sum_assignment(-sim_matrix)
    matched = []
    for r, c in zip(row_ind, col_ind):
        sim = float(sim_matrix[r, c])
        if sim >= threshold:
            matched.append((unmatched_preds[r], unmatched_gold[c], round(sim, 4)))
    return matched


def classify_noise_token(term: str, company_noise: set = None) -> bool:
    """Identifies non-skill false positives (boilerplate verbs, generic nouns, companies, URLs)."""
    low = normalize_exact(term)
    if not low:
        return False
    if low in GENERIC_NOISE_VERBS_AND_FILLER:
        return True
    if company_noise and low in company_noise:
        return True
    if re.search(r"\.(?:com|org|io|net|co|edu|in)\b", low) and low not in {
        "node.js", "next.js", "vue.js", "express.js", "three.js", "react.js", ".net", "asp.net"
    }:
        return True
    if len(low.split()) == 1 and re.fullmatch(r"[\d.%+-]+", low):
        return True
    return False


def evaluate_extraction_records(
    records: list,
    alias_map: dict,
    emb_handler=None,
    company_noise: set = None,
    semantic_threshold: float = 0.80,
) -> dict:
    """
    Evaluates a list of dicts: {'doc_id', 'doc_type', 'gold_skills', 'pred_skills', 'elapsed_ms'}.
    Computes Micro/Macro Exact, Alias-Normalized, One-to-One Semantic F1,
    Noise Leakage Rate, and timing metrics.
    """
    totals = {
        "exact": {"tp": 0, "fp": 0, "fn": 0, "p_list": [], "r_list": [], "f1_list": []},
        "alias": {"tp": 0, "fp": 0, "fn": 0, "p_list": [], "r_list": [], "f1_list": []},
        "semantic": {"tp": 0, "fp": 0, "fn": 0, "p_list": [], "r_list": [], "f1_list": []},
    }
    total_pred_items = 0
    total_unmatched_fp = 0
    total_semantic_fp = 0
    total_noise_fp = 0
    noise_examples = []
    timings = []
    per_doc_rows = []
    total_gold_items = 0

    for rec in records:
        gold_raw = list(rec["gold_skills"])
        pred_raw = list(rec["pred_skills"])
        timings.append(float(rec.get("elapsed_ms", 0.0)))

        # Deduplicate per level
        gold_exact = {normalize_exact(g) for g in gold_raw if normalize_exact(g)}
        pred_exact = {normalize_exact(p) for p in pred_raw if normalize_exact(p)}
        total_gold_items += len(gold_exact)
        total_pred_items += len(pred_exact)

        # 1. Exact
        tp_e = len(gold_exact & pred_exact)
        fp_e = len(pred_exact - gold_exact)
        fn_e = len(gold_exact - pred_exact)
        totals["exact"]["tp"] += tp_e
        totals["exact"]["fp"] += fp_e
        totals["exact"]["fn"] += fn_e
        pe, re_, f1e = _prf_macro_doc(len(pred_exact), len(gold_exact), tp_e)
        totals["exact"]["p_list"].append(pe)
        totals["exact"]["r_list"].append(re_)
        totals["exact"]["f1_list"].append(f1e)

        # 2. Alias-Normalized
        gold_alias = {normalize_alias(g, alias_map) for g in gold_raw if normalize_alias(g, alias_map)}
        pred_alias = {normalize_alias(p, alias_map) for p in pred_raw if normalize_alias(p, alias_map)}
        alias_matches = gold_alias & pred_alias
        tp_a = len(alias_matches)
        fp_a_set = pred_alias - gold_alias
        fn_a_set = gold_alias - pred_alias
        totals["alias"]["tp"] += tp_a
        totals["alias"]["fp"] += len(fp_a_set)
        totals["alias"]["fn"] += len(fn_a_set)
        pa, ra, f1a = _prf_macro_doc(len(pred_alias), len(gold_alias), tp_a)
        totals["alias"]["p_list"].append(pa)
        totals["alias"]["r_list"].append(ra)
        totals["alias"]["f1_list"].append(f1a)

        # 3. One-to-One Semantic Matching on remaining unmatched alias items
        rem_preds = sorted(fp_a_set)
        rem_gold = sorted(fn_a_set)
        sem_pairs = one_to_one_semantic_match(
            rem_preds, rem_gold, emb_handler=emb_handler, threshold=semantic_threshold
        )
        matched_sem_preds = {p for p, _, _ in sem_pairs}
        tp_s = tp_a + len(sem_pairs)
        fp_s_set = fp_a_set - matched_sem_preds
        fn_s = max(0, len(gold_alias) - tp_s)
        totals["semantic"]["tp"] += tp_s
        totals["semantic"]["fp"] += len(fp_s_set)
        totals["semantic"]["fn"] += fn_s
        ps, rs, f1s = _prf_macro_doc(len(pred_alias), len(gold_alias), tp_s)
        totals["semantic"]["p_list"].append(ps)
        totals["semantic"]["r_list"].append(rs)
        totals["semantic"]["f1_list"].append(f1s)

        # Noise leakage over true false positives (unmatched semantically)
        total_unmatched_fp += len(fp_a_set)
        total_semantic_fp += len(fp_s_set)
        doc_noise = [fp for fp in sorted(fp_s_set) if classify_noise_token(fp, company_noise=company_noise)]
        total_noise_fp += len(doc_noise)
        for nk in doc_noise:
            noise_examples.append({"doc_id": rec["doc_id"], "doc_type": rec["doc_type"], "leaked_token": nk})

        per_doc_rows.append({
            "doc_id": rec["doc_id"],
            "doc_type": rec["doc_type"],
            "gold_count": len(gold_exact),
            "pred_count": len(pred_exact),
            "exact_f1": round(f1e, 4),
            "alias_f1": round(f1a, 4),
            "semantic_f1": round(f1s, 4),
            "noise_fp_count": len(doc_noise),
            "total_unmatched_fp": len(fp_s_set),
            "elapsed_ms": round(float(rec.get("elapsed_ms", 0.0)), 2),
        })

    summary = {
        "num_documents": len(records),
        "total_gold_skills": total_gold_items,
        "total_predicted_skills": total_pred_items,
    }
    for lvl in ("exact", "alias", "semantic"):
        d = totals[lvl]
        micro = _prf(d["tp"], d["fp"], d["fn"])
        summary[lvl] = {
            "micro": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in micro.items()},
            "macro": {
                "precision": round(float(np.mean(d["p_list"])) if d["p_list"] else 0.0, 4),
                "recall": round(float(np.mean(d["r_list"])) if d["r_list"] else 0.0, 4),
                "f1": round(float(np.mean(d["f1_list"])) if d["f1_list"] else 0.0, 4),
            },
        }

    summary["noise_leakage"] = {
        "strict_noise_fp_count": total_noise_fp,
        "total_semantic_fp_count": total_semantic_fp,
        "strict_noise_leakage_pct": round((total_noise_fp / total_pred_items) * 100.0, 2) if total_pred_items else 0.0,
        "overall_false_discovery_pct": round((total_semantic_fp / total_pred_items) * 100.0, 2) if total_pred_items else 0.0,
        "noise_examples": noise_examples[:80],
    }

    arr = np.asarray(timings, dtype=np.float64) if timings else np.asarray([0.0])
    summary["timing_ms"] = {
        "mean_ms": round(float(np.mean(arr)), 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "min_ms": round(float(np.min(arr)), 2),
        "max_ms": round(float(np.max(arr)), 2),
        "total_s": round(float(np.sum(arr) / 1000.0), 2),
    }
    summary["per_document"] = per_doc_rows
    return summary


def evaluate_core_vs_preferred(matcher, jd_docs: list, alias_map: dict, pred_records_by_id: dict = None) -> dict:
    """
    Evaluates production `SkillDecomposedMatcher._classify_core_vs_preferred_skills` on JDs:
      1. `on_gold_skills`: Isolates Core vs Preferred classifier on ground-truth skills.
      2. `on_matched_extracted_skills`: End-to-end Core vs Preferred performance on extracted true positives.
    """
    y_true_gold, y_pred_gold = [], []
    y_true_ext, y_pred_ext = [], []
    per_jd = []

    for doc in jd_docs:
        core_gold_norm = {normalize_alias(s, alias_map) for s in doc.core_skills}
        pref_gold_norm = {normalize_alias(s, alias_map) for s in doc.preferred_skills}
        gold_norm_all = core_gold_norm | pref_gold_norm

        # 1. Intrinsic Classifier Evaluation (pass ground-truth skills)
        pred_core_g, pred_pref_g = matcher._classify_core_vs_preferred_skills(doc.text, set(doc.gold_skills))
        pred_core_g_norm = {normalize_alias(s, alias_map) for s in pred_core_g}

        doc_true, doc_pred = [], []
        for g_skill in sorted(gold_norm_all):
            yt = 1 if g_skill in core_gold_norm else 0
            yp = 1 if g_skill in pred_core_g_norm else 0
            y_true_gold.append(yt)
            y_pred_gold.append(yp)
            doc_true.append(yt)
            doc_pred.append(yp)

        doc_acc = float(accuracy_score(doc_true, doc_pred)) if doc_true else 0.0

        # 2. End-to-End Evaluation on Extracted True Positives
        ext_tp_count = 0
        if pred_records_by_id and doc.doc_id in pred_records_by_id:
            extracted_raw = set(pred_records_by_id[doc.doc_id]["pred_skills"])
            pred_core_e, _ = matcher._classify_core_vs_preferred_skills(doc.text, extracted_raw)
            pred_core_e_norm = {normalize_alias(s, alias_map) for s in pred_core_e}
            ext_norm_map = {normalize_alias(s, alias_map): s for s in extracted_raw}
            for norm_sk in sorted(set(ext_norm_map.keys()) & gold_norm_all):
                yt = 1 if norm_sk in core_gold_norm else 0
                yp = 1 if norm_sk in pred_core_e_norm else 0
                y_true_ext.append(yt)
                y_pred_ext.append(yp)
                ext_tp_count += 1

        per_jd.append({
            "doc_id": doc.doc_id,
            "source": doc.source,
            "gold_core_count": len(core_gold_norm),
            "gold_preferred_count": len(pref_gold_norm),
            "intrinsic_accuracy": round(doc_acc, 4),
            "extracted_tp_classified": ext_tp_count,
        })

    def _compute_cls_stats(y_true, y_pred):
        if not y_true:
            return {"support": 0, "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
        acc = float(accuracy_score(y_true, y_pred))
        p_core, r_core, f1_core, _ = precision_recall_fscore_support(
            y_true, y_pred, pos_label=1, average="binary", zero_division=0
        )
        p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        return {
            "support": len(y_true),
            "core_positive_support": int(sum(y_true)),
            "preferred_support": int(len(y_true) - sum(y_true)),
            "accuracy": round(acc, 4),
            "precision_core": round(float(p_core), 4),
            "recall_core": round(float(r_core), 4),
            "f1_core": round(float(f1_core), 4),
            "macro_precision": round(float(p_mac), 4),
            "macro_recall": round(float(r_mac), 4),
            "macro_f1": round(float(f1_mac), 4),
        }

    return {
        "on_gold_skills": _compute_cls_stats(y_true_gold, y_pred_gold),
        "on_matched_extracted_skills": _compute_cls_stats(y_true_ext, y_pred_ext),
        "per_jd": per_jd,
    }
