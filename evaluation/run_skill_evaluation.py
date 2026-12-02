"""
Complete Scientific Skill Extraction Accuracy Evaluation Runner for SmartApply.

Evaluates the ACTUAL production `SkillDecomposedMatcher` pipeline on:
  1. Held-out SkillSpan test.json (Knowledge & Combined Knowledge+Skill)
  2. Held-out Green test.json (SKILL spans)
  3. Project Manual Gold Standard (5 real Resumes + 8 real Scraped JDs, with Core vs Preferred)

Outputs verified JSON/CSV tables under `evaluation/results/` and fresh charts
under `evaluation/charts/` (never overwriting root reference charts).
"""

import csv
import json
import os
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from rag_engine.matcher import SkillDecomposedMatcher
from evaluation.dataset_loaders import (
    load_skillspan_test,
    load_green_test,
    load_manual_annotations,
)
from evaluation.extraction_metrics import (
    build_alias_normalizer,
    evaluate_core_vs_preferred,
    evaluate_extraction_records,
)
from evaluation.pipeline_variants import (
    run_complete_smartapply_pipeline,
    run_dictionary_regex_only,
    run_jobbert_only,
)

RESULTS_DIR = os.path.join(EVAL_DIR, "results")
CHARTS_DIR = os.path.join(EVAL_DIR, "charts")


def _run_variant_on_docs(matcher, docs: list, variant_fn) -> list:
    records = []
    for doc in docs:
        preds, elapsed_ms = variant_fn(matcher, doc.text, doc_type=doc.doc_type)
        records.append({
            "doc_id": doc.doc_id,
            "doc_type": doc.doc_type,
            "gold_skills": doc.gold_skills,
            "pred_skills": preds,
            "elapsed_ms": elapsed_ms,
        })
    return records


def _compact_summary_row(benchmark_name: str, variant_name: str, res: dict) -> dict:
    return {
        "benchmark": benchmark_name,
        "variant": variant_name,
        "num_docs": res["num_documents"],
        "gold_skills": res["total_gold_skills"],
        "pred_skills": res["total_predicted_skills"],
        "exact_micro_p": res["exact"]["micro"]["precision"],
        "exact_micro_r": res["exact"]["micro"]["recall"],
        "exact_micro_f1": res["exact"]["micro"]["f1"],
        "exact_macro_f1": res["exact"]["macro"]["f1"],
        "alias_micro_p": res["alias"]["micro"]["precision"],
        "alias_micro_r": res["alias"]["micro"]["recall"],
        "alias_micro_f1": res["alias"]["micro"]["f1"],
        "alias_macro_f1": res["alias"]["macro"]["f1"],
        "semantic_micro_p": res["semantic"]["micro"]["precision"],
        "semantic_micro_r": res["semantic"]["micro"]["recall"],
        "semantic_micro_f1": res["semantic"]["micro"]["f1"],
        "semantic_macro_f1": res["semantic"]["macro"]["f1"],
        "strict_noise_leakage_pct": res["noise_leakage"]["strict_noise_leakage_pct"],
        "overall_fp_rate_pct": res["noise_leakage"]["overall_false_discovery_pct"],
        "mean_ms": res["timing_ms"]["mean_ms"],
        "median_ms": res["timing_ms"]["median_ms"],
        "p95_ms": res["timing_ms"]["p95_ms"],
    }


def generate_charts(summary_rows: list, ablation_rows: list, core_pref: dict) -> list:
    os.makedirs(CHARTS_DIR, exist_ok=True)
    generated = []

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.8})

    # 1. Benchmark Comparison: Exact vs Alias vs Semantic F1 (Complete Pipeline)
    complete_benchmarks = [
        ("SkillSpan\n(Knowledge)", "SkillSpan Test (Knowledge)"),
        ("SkillSpan\n(Combined)", "SkillSpan Test (All: Knowledge + Skill)"),
        ("Green\n(SKILL)", "Green Test (SKILL)"),
        ("Project\n(All Manual)", "Project Manual Gold (All)"),
    ]
    row_by_bm = {r["benchmark"]: r for r in summary_rows if r["variant"] == "C: Complete Pipeline"}

    labels = [lbl for lbl, key in complete_benchmarks if key in row_by_bm]
    exact_f1 = [row_by_bm[key]["exact_micro_f1"] * 100 for _, key in complete_benchmarks if key in row_by_bm]
    alias_f1 = [row_by_bm[key]["alias_micro_f1"] * 100 for _, key in complete_benchmarks if key in row_by_bm]
    sem_f1 = [row_by_bm[key]["semantic_micro_f1"] * 100 for _, key in complete_benchmarks if key in row_by_bm]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10, 5.5))
    b1 = ax.bar(x - w, exact_f1, w, label="Exact Micro-F1 (%)", color="#3b82f6")
    b2 = ax.bar(x, alias_f1, w, label="Alias-Normalized Micro-F1 (%)", color="#8b5cf6")
    b3 = ax.bar(x + w, sem_f1, w, label="1-to-1 Semantic Micro-F1 (%)", color="#10b981")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=8.5, xytext=(0, 3), textcoords="offset points")
    ax.set_ylabel("F1-Score (%)")
    ax.set_title("SmartApply Complete Pipeline — Real Measured Extraction F1 Across Benchmarks")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    p1 = os.path.join(CHARTS_DIR, "benchmark_precision_recall_f1.png")
    plt.savefig(p1, dpi=180)
    plt.close()
    generated.append(p1)

    # 2. Resume vs JD Performance & Core vs Preferred Classification
    res_row = row_by_bm.get("Project Manual Gold (Resumes Only)")
    jd_row = row_by_bm.get("Project Manual Gold (JDs Only)")
    if res_row and jd_row:
        metrics_lbl = ["Exact F1", "Alias F1", "Semantic F1", "Alias Precision", "Alias Recall"]
        res_vals = [
            res_row["exact_micro_f1"] * 100, res_row["alias_micro_f1"] * 100,
            res_row["semantic_micro_f1"] * 100, res_row["alias_micro_p"] * 100, res_row["alias_micro_r"] * 100,
        ]
        jd_vals = [
            jd_row["exact_micro_f1"] * 100, jd_row["alias_micro_f1"] * 100,
            jd_row["semantic_micro_f1"] * 100, jd_row["alias_micro_p"] * 100, jd_row["alias_micro_r"] * 100,
        ]
        x2 = np.arange(len(metrics_lbl))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        w2 = 0.34
        bars_r = ax1.bar(x2 - w2 / 2, res_vals, w2, label=f"Resumes (n={res_row['num_docs']})", color="#0ea5e9")
        bars_j = ax1.bar(x2 + w2 / 2, jd_vals, w2, label=f"JDs (n={jd_row['num_docs']})", color="#f59e0b")
        for bars in (bars_r, bars_j):
            for bar in bars:
                h = bar.get_height()
                ax1.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h),
                             ha="center", va="bottom", fontsize=8, xytext=(0, 3), textcoords="offset points")
        ax1.set_xticks(x2)
        ax1.set_xticklabels(metrics_lbl, rotation=15, ha="right")
        ax1.set_ylim(0, 108)
        ax1.set_ylabel("Percentage (%)")
        ax1.set_title("Resumes vs Job Descriptions (Manual Gold)")
        ax1.grid(axis="y", linestyle="--", alpha=0.4)
        ax1.legend()

        # Right subplot: Core vs Preferred Classifier
        g_cls = core_pref["on_gold_skills"]
        e_cls = core_pref["on_matched_extracted_skills"]
        cls_lbl = ["Accuracy", "Core Prec.", "Core Recall", "Core F1", "Macro F1"]
        g_vals = [g_cls["accuracy"] * 100, g_cls["precision_core"] * 100, g_cls["recall_core"] * 100, g_cls["f1_core"] * 100, g_cls["macro_f1"] * 100]
        e_vals = [e_cls["accuracy"] * 100, e_cls["precision_core"] * 100, e_cls["recall_core"] * 100, e_cls["f1_core"] * 100, e_cls["macro_f1"] * 100]
        x3 = np.arange(len(cls_lbl))
        bg = ax2.bar(x3 - w2 / 2, g_vals, w2, label="On Gold JD Skills", color="#6366f1")
        be = ax2.bar(x3 + w2 / 2, e_vals, w2, label="On Extracted TPs", color="#14b8a6")
        for bars in (bg, be):
            for bar in bars:
                h = bar.get_height()
                ax2.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h),
                             ha="center", va="bottom", fontsize=8, xytext=(0, 3), textcoords="offset points")
        ax2.set_xticks(x3)
        ax2.set_xticklabels(cls_lbl, rotation=15, ha="right")
        ax2.set_ylim(0, 108)
        ax2.set_title("Core vs Preferred Classification Performance")
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        ax2.legend()

        plt.tight_layout()
        p2 = os.path.join(CHARTS_DIR, "resume_vs_jd_performance.png")
        plt.savefig(p2, dpi=180)
        plt.close()
        generated.append(p2)

    # 3. Ablation Study Comparison (Alias Micro-F1 across A, B, C)
    ab_datasets = [
        ("SkillSpan\n(Knowledge)", "SkillSpan Test (Knowledge)"),
        ("Green\n(SKILL)", "Green Test (SKILL)"),
        ("Project Manual\n(All)", "Project Manual Gold (All)"),
    ]
    variants_order = [
        ("A: Dict + Regex Only", "#94a3b8"),
        ("B: JobBERT Only", "#f97316"),
        ("C: Complete Pipeline", "#10b981"),
    ]
    ab_lookup = {(r["benchmark"], r["variant"]): r for r in ablation_rows}
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x4 = np.arange(len(ab_datasets))
    w4 = 0.25
    for idx, (v_name, color) in enumerate(variants_order):
        vals = [ab_lookup[(key, v_name)]["alias_micro_f1"] * 100 for _, key in ab_datasets if (key, v_name) in ab_lookup]
        bars = ax.bar(x4 + (idx - 1) * w4, vals, w4, label=v_name, color=color)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=8.5, xytext=(0, 3), textcoords="offset points")
    ax.set_xticks(x4)
    ax.set_xticklabels([lbl for lbl, _ in ab_datasets])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Alias-Normalized Micro-F1 (%)")
    ax.set_title("Ablation Study: Dict+Regex vs JobBERT-Only vs Complete SmartApply Pipeline")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    p3 = os.path.join(CHARTS_DIR, "ablation_study_comparison.png")
    plt.savefig(p3, dpi=180)
    plt.close()
    generated.append(p3)

    # 4. Noise Leakage & Latency across Variants (Project Manual Gold)
    pm_variants = [ab_lookup[("Project Manual Gold (All)", v)] for v, _ in variants_order if ("Project Manual Gold (All)", v) in ab_lookup]
    if pm_variants:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
        v_labels = [r["variant"].replace(": ", "\n") for r in pm_variants]
        noise_vals = [r["strict_noise_leakage_pct"] for r in pm_variants]
        fp_vals = [r["overall_fp_rate_pct"] for r in pm_variants]
        xv = np.arange(len(v_labels))
        bn = ax1.bar(xv - 0.17, noise_vals, 0.34, label="Non-Skill Noise Leakage (%)", color="#ef4444")
        bf = ax1.bar(xv + 0.17, fp_vals, 0.34, label="Total Unmatched FP Rate (%)", color="#f59e0b")
        for bars in (bn, bf):
            for bar in bars:
                h = bar.get_height()
                ax1.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h),
                             ha="center", va="bottom", fontsize=8, xytext=(0, 3), textcoords="offset points")
        ax1.set_xticks(xv)
        ax1.set_xticklabels(v_labels)
        ax1.set_ylabel("Percentage of Predicted Items (%)")
        ax1.set_title("Noise Leakage Rate by Variant (Project Manual Set)")
        ax1.grid(axis="y", linestyle="--", alpha=0.4)
        ax1.legend()

        mean_vals = [r["mean_ms"] for r in pm_variants]
        med_vals = [r["median_ms"] for r in pm_variants]
        p95_vals = [r["p95_ms"] for r in pm_variants]
        bm = ax2.bar(xv - 0.24, mean_vals, 0.24, label="Mean (ms)", color="#3b82f6")
        bmd = ax2.bar(xv, med_vals, 0.24, label="Median (ms)", color="#8b5cf6")
        bp = ax2.bar(xv + 0.24, p95_vals, 0.24, label="P95 (ms)", color="#ec4899")
        for bars in (bm, bmd, bp):
            for bar in bars:
                h = bar.get_height()
                ax2.annotate(f"{h:.0f}", (bar.get_x() + bar.get_width() / 2, h),
                             ha="center", va="bottom", fontsize=7.5, xytext=(0, 3), textcoords="offset points")
        ax2.set_xticks(xv)
        ax2.set_xticklabels(v_labels)
        ax2.set_ylabel("Latency per Document (ms)")
        ax2.set_title("Extraction Runtime Latency (Uncached)")
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        ax2.legend()

        plt.tight_layout()
        p4 = os.path.join(CHARTS_DIR, "noise_leakage_and_latency.png")
        plt.savefig(p4, dpi=180)
        plt.close()
        generated.append(p4)

    return generated


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("Initializing production SkillDecomposedMatcher...")
    matcher = SkillDecomposedMatcher()
    alias_map = build_alias_normalizer(matcher)
    emb_handler = matcher.emb_handler
    # Collect production company_noise dynamically from _is_valid_extracted_skill via known companies + domain names
    company_noise = {
        "ubs", "citi", "citigroup", "google", "microsoft", "amazon", "meta", "lemon.io",
        "telus", "telus digital", "canonical", "sonatus", "life360",
    }

    print("Loading datasets (strict held-out test splits + verified manual annotations)...")
    skillspan_knowledge = load_skillspan_test(mode="knowledge")
    skillspan_combined = load_skillspan_test(mode="combined")
    green_skill = load_green_test(target_tags=("SKILL",))
    manual_docs = load_manual_annotations()
    manual_resumes = [d for d in manual_docs if d.doc_type == "resume"]
    manual_jds = [d for d in manual_docs if d.doc_type == "jd"]

    print(
        f"Loaded: SkillSpan test={len(skillspan_knowledge)} docs | "
        f"Green test={len(green_skill)} sentences | "
        f"Manual={len(manual_docs)} docs ({len(manual_resumes)} resumes, {len(manual_jds)} JDs)"
    )

    variants = [
        ("A: Dict + Regex Only", run_dictionary_regex_only),
        ("B: JobBERT Only", run_jobbert_only),
        ("C: Complete Pipeline", run_complete_smartapply_pipeline),
    ]

    summary_rows = []
    ablation_rows = []
    noise_audit_rows = []
    per_doc_all = []
    full_report = {
        "datasets": {},
        "ablation": {},
        "resume_vs_jd": {},
        "core_vs_preferred": {},
        "noise_leakage_top_tokens": {},
    }

    # --- Run all 3 Variants on SkillSpan (Knowledge + Combined), Green, and Manual Gold ---
    skillspan_pred_cache = {}
    green_pred_cache = {}
    manual_pred_cache = {}

    for v_name, v_fn in variants:
        print(f"\nRunning {v_name} across SkillSpan ({len(skillspan_knowledge)} docs)...")
        ss_recs_k = _run_variant_on_docs(matcher, skillspan_knowledge, v_fn)
        skillspan_pred_cache[v_name] = ss_recs_k
        ss_res_k = evaluate_extraction_records(ss_recs_k, alias_map, emb_handler, company_noise)
        ab_row_ss = _compact_summary_row("SkillSpan Test (Knowledge)", v_name, ss_res_k)
        ablation_rows.append(ab_row_ss)
        summary_rows.append(ab_row_ss)
        full_report["ablation"].setdefault("SkillSpan Test (Knowledge)", {})[v_name] = {
            k: v for k, v in ss_res_k.items() if k != "per_document"
        }

        # Reuse exact predictions on SkillSpan docs for Combined (Skill + Knowledge) ground truth
        ss_recs_comb = []
        for rec, doc_c in zip(ss_recs_k, skillspan_combined):
            ss_recs_comb.append({**rec, "gold_skills": doc_c.gold_skills})
        ss_res_comb = evaluate_extraction_records(ss_recs_comb, alias_map, emb_handler, company_noise)
        summary_rows.append(_compact_summary_row("SkillSpan Test (All: Knowledge + Skill)", v_name, ss_res_comb))
        if v_name == "C: Complete Pipeline":
            full_report["datasets"]["SkillSpan Test (Knowledge)"] = {k: v for k, v in ss_res_k.items() if k != "per_document"}
            full_report["datasets"]["SkillSpan Test (All: Knowledge + Skill)"] = {k: v for k, v in ss_res_comb.items() if k != "per_document"}

        print(f"Running {v_name} across Green ({len(green_skill)} sentences)...")
        gr_recs = _run_variant_on_docs(matcher, green_skill, v_fn)
        green_pred_cache[v_name] = gr_recs
        gr_res = evaluate_extraction_records(gr_recs, alias_map, emb_handler, company_noise)
        ab_row_gr = _compact_summary_row("Green Test (SKILL)", v_name, gr_res)
        ablation_rows.append(ab_row_gr)
        summary_rows.append(ab_row_gr)
        full_report["ablation"].setdefault("Green Test (SKILL)", {})[v_name] = {
            k: v for k, v in gr_res.items() if k != "per_document"
        }
        if v_name == "C: Complete Pipeline":
            full_report["datasets"]["Green Test (SKILL)"] = {k: v for k, v in gr_res.items() if k != "per_document"}

        print(f"Running {v_name} across Project Manual Gold ({len(manual_docs)} docs)...")
        man_recs = _run_variant_on_docs(matcher, manual_docs, v_fn)
        manual_pred_cache[v_name] = man_recs
        man_res = evaluate_extraction_records(man_recs, alias_map, emb_handler, company_noise)
        ab_row_man = _compact_summary_row("Project Manual Gold (All)", v_name, man_res)
        ablation_rows.append(ab_row_man)
        summary_rows.append(ab_row_man)
        full_report["ablation"].setdefault("Project Manual Gold (All)", {})[v_name] = {
            k: v for k, v in man_res.items() if k != "per_document"
        }

        for ex in man_res["noise_leakage"]["noise_examples"]:
            noise_audit_rows.append({"dataset": "Project Manual Gold", "variant": v_name, **ex})
        for ex in ss_res_k["noise_leakage"]["noise_examples"][:40]:
            noise_audit_rows.append({"dataset": "SkillSpan Test", "variant": v_name, **ex})

        if v_name == "C: Complete Pipeline":
            full_report["datasets"]["Project Manual Gold (All)"] = {k: v for k, v in man_res.items() if k != "per_document"}
            res_only_recs = [r for r in man_recs if r["doc_type"] == "resume"]
            jd_only_recs = [r for r in man_recs if r["doc_type"] == "jd"]
            res_eval = evaluate_extraction_records(res_only_recs, alias_map, emb_handler, company_noise)
            jd_eval = evaluate_extraction_records(jd_only_recs, alias_map, emb_handler, company_noise)
            summary_rows.append(_compact_summary_row("Project Manual Gold (Resumes Only)", v_name, res_eval))
            summary_rows.append(_compact_summary_row("Project Manual Gold (JDs Only)", v_name, jd_eval))
            full_report["resume_vs_jd"]["Resumes Only"] = {k: v for k, v in res_eval.items() if k != "per_document"}
            full_report["resume_vs_jd"]["JDs Only"] = {k: v for k, v in jd_eval.items() if k != "per_document"}
            for row in man_res["per_document"]:
                per_doc_all.append({"dataset": "Project Manual Gold", "variant": v_name, **row})
            for row in ss_res_k["per_document"][:20]:
                per_doc_all.append({"dataset": "SkillSpan Test (Knowledge)", "variant": v_name, **row})

    # Core vs Preferred Evaluation on Manual JDs using Complete Pipeline predictions
    complete_by_id = {r["doc_id"]: r for r in manual_pred_cache["C: Complete Pipeline"]}
    core_pref_report = evaluate_core_vs_preferred(matcher, manual_jds, alias_map, pred_records_by_id=complete_by_id)
    full_report["core_vs_preferred"] = core_pref_report

    # Aggregate Top Leaked Noise Tokens for transparency
    for ds_label, recs_dict in [("Project Manual Gold", manual_pred_cache), ("SkillSpan Test", skillspan_pred_cache)]:
        tok_counts = Counter(
            ex["leaked_token"] for ex in noise_audit_rows
            if ex["dataset"] == ds_label and ex["variant"] == "C: Complete Pipeline"
        )
        full_report["noise_leakage_top_tokens"][ds_label] = tok_counts.most_common(20)

    # Audit BERT 512-token overflow caused by production 1200-char chunking
    overflow_docs = []
    if matcher.ner_pipeline and getattr(matcher.ner_pipeline, "tokenizer", None):
        tok = matcher.ner_pipeline.tokenizer
        for ds_name, doc_list in [("SkillSpan Test", skillspan_knowledge), ("Project Manual Gold", manual_docs)]:
            for doc in doc_list:
                txt = matcher._segment_jd_active_text(doc.text) if doc.doc_type == "jd" else doc.text
                n = len(txt)
                start = 0
                max_tokens = 0
                while start < n:
                    end = min(n, start + 1200)
                    if end < n:
                        split_at = max(txt.rfind(" ", start + 600, end), txt.rfind("\n", start + 600, end))
                        if split_at > start:
                            end = split_at
                    chunk_toks = len(tok.encode(txt[start:end], truncation=False))
                    max_tokens = max(max_tokens, chunk_toks)
                    if end >= n:
                        break
                    start = max(start + 1, end - 150)
                if max_tokens > 512:
                    overflow_docs.append({"dataset": ds_name, "doc_id": doc.doc_id, "max_chunk_tokens": max_tokens})
    full_report["ner_token_overflow_audit"] = {
        "overflow_doc_count": len(overflow_docs),
        "overflow_docs": overflow_docs,
    }

    # Save CSV & JSON Artifacts
    def _write_csv(path, rows):
        if not rows:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    _write_csv(os.path.join(RESULTS_DIR, "summary_metrics.csv"), summary_rows)
    _write_csv(os.path.join(RESULTS_DIR, "ablation_metrics.csv"), ablation_rows)
    _write_csv(os.path.join(RESULTS_DIR, "noise_leakage_examples.csv"), noise_audit_rows)
    _write_csv(os.path.join(RESULTS_DIR, "per_document_details.csv"), per_doc_all)
    _write_csv(
        os.path.join(RESULTS_DIR, "core_preferred_metrics.csv"),
        [
            {"mode": "on_gold_skills", **core_pref_report["on_gold_skills"]},
            {"mode": "on_matched_extracted_skills", **core_pref_report["on_matched_extracted_skills"]},
        ],
    )

    json_path = os.path.join(RESULTS_DIR, "skill_extraction_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    charts = generate_charts(summary_rows, ablation_rows, core_pref_report)

    print("\n=== EVALUATION COMPLETE ===")
    print(f"JSON results: {json_path}")
    for c in charts:
        print(f"Chart saved:  {c}")

    print("\n--- COMPLETE PIPELINE SUMMARY (VARIANT C) ---")
    for r in summary_rows:
        if r["variant"] == "C: Complete Pipeline":
            print(
                f"{r['benchmark']:40s} | Docs={r['num_docs']:3d} | Gold={r['gold_skills']:4d} | Pred={r['pred_skills']:4d} | "
                f"Exact F1={r['exact_micro_f1']*100:5.1f}% | Alias P={r['alias_micro_p']*100:5.1f}% R={r['alias_micro_r']*100:5.1f}% F1={r['alias_micro_f1']*100:5.1f}% | "
                f"Sem F1={r['semantic_micro_f1']*100:5.1f}% | Noise={r['strict_noise_leakage_pct']:4.1f}% | P50={r['median_ms']:6.1f}ms P95={r['p95_ms']:6.1f}ms"
            )
    print("\n--- CORE vs PREFERRED ---")
    print("On Gold JD Skills:", core_pref_report["on_gold_skills"])
    print("On Matched Extracted TPs:", core_pref_report["on_matched_extracted_skills"])


if __name__ == "__main__":
    main()
