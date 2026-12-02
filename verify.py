import os
import sys
import numpy as np

# Adjust path to enable absolute imports from parent directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from database.models import init_db, get_db_connection
from rag_engine.matcher import SkillDecomposedMatcher, calculate_recos_similarity, calculate_cosine_similarity
from llm_module.generator import AgenticLLMEngine
from job_scraper.scraper import CareerPortalScraper
from automation.applier import AutomatedApplier
from evaluation.metrics import EvaluatorMetrics


def print_banner(text):
    print("\n" + "=" * 64)
    print(f" {text.upper()} ")
    print("=" * 64)


def _extract_text_from_file(filepath: str) -> str:
    """Extracts plain text from PDF, DOCX, or TXT resume files with safe text fallback."""
    lower = filepath.lower()
    if lower.endswith(".pdf"):
        try:
            import pdfplumber
            with pdfplumber.open(filepath) as pdf:
                extracted = "\n".join(p.extract_text() for p in pdf.pages if p.extract_text())
                if extracted.strip():
                    return extracted
        except Exception:
            pass
    elif lower.endswith(".docx"):
        try:
            import docx
            doc = docx.Document(filepath)
            extracted = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
            if extracted.strip():
                return extracted
        except Exception:
            pass
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def load_live_resume(cli_path: str = None) -> tuple:
    """
    Loads the live resume without hardcoding:
      1. Optional CLI file path (`python verify.py path/to/resume.pdf`)
      2. Latest resume uploaded in the UI (`uploaded_resumes` table in database.db)
      3. Local `resume.pdf` or `database/resume.pdf` in the workspace (if valid text)
      4. Informative fallback sample if no resume has been uploaded yet
    """
    if cli_path and os.path.exists(cli_path):
        text = _extract_text_from_file(cli_path)
        if len(text.strip()) >= 20 and "%PDF-" not in text:
            return os.path.basename(cli_path), text, "CLI file argument"

    with get_db_connection() as conn:
        row = conn.execute(
            "SELECT filename, resume_text, uploaded_at FROM uploaded_resumes ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row and row["resume_text"] and len(row["resume_text"].strip()) >= 20:
            return row["filename"], row["resume_text"], f"UI Upload ({row['uploaded_at']})"

    for fallback_pdf in ("resume.pdf", os.path.join("database", "resume.pdf")):
        if os.path.exists(fallback_pdf):
            text = _extract_text_from_file(fallback_pdf)
            if len(text.strip()) >= 40 and "%PDF-" not in text:
                return fallback_pdf, text, "Workspace PDF"

    sample_text = (
        "Alex Mercer | Backend Software Engineer\n"
        "Email: alex.mercer@example.com | LinkedIn: linkedin.com/in/alexmercer | Pune\n"
        "SUMMARY: Java & Python Backend Engineer (2022 - Present, 4 years experience) building FinTech REST APIs.\n"
        "SKILLS: Java, Spring Boot, Python, SQL, PostgreSQL, Docker, REST APIs, Git\n"
        "EXPERIENCE:\n"
        "- Engineered microservices in Java, Spring Boot, and Python serving 300k daily requests, cutting latency by 30%.\n"
        "- Optimized PostgreSQL and SQL queries across payment pipelines.\n"
        "EDUCATION: B.Tech in Computer Science & Engineering"
    )
    return "No UI resume uploaded yet (fallback sample)", sample_text, "Fallback Sample (upload a resume in UI first)"


def run_tests(resume_path_arg: str = None, use_saved_job: bool = False):
    print_banner("SmartApply — Live End-to-End Validation Suite")

    # 1. LIVE SQLITE DATABASE LAYER
    print("\n[TEST 1] Inspecting SQLite database layer...")
    init_db()
    with get_db_connection() as conn:
        cursor = conn.cursor()
        app_count = cursor.execute("SELECT COUNT(*) FROM applications").fetchone()[0]
        graph_count = cursor.execute("SELECT COUNT(*) FROM career_knowledge_graph").fetchone()[0]
        prompt_count = cursor.execute("SELECT COUNT(*) FROM prompt_performance").fetchone()[0]
        resume_count = cursor.execute("SELECT COUNT(*) FROM uploaded_resumes").fetchone()[0]
        latest_resume = cursor.execute(
            "SELECT filename, inferred_role, uploaded_at FROM uploaded_resumes ORDER BY id DESC LIMIT 1"
        ).fetchone()
        latest_app = cursor.execute(
            "SELECT id, company, role, match_score, status, jd, cover_letter_path FROM applications ORDER BY id DESC LIMIT 1"
        ).fetchone()

    print(f" -> Applications stored: {app_count} records")
    print(f" -> Uploaded resumes stored: {resume_count} records")
    print(f" -> Career mobility edges: {graph_count} records")
    print(f" -> AFLOW prompt logs: {prompt_count} records")
    if latest_resume:
        print(f" -> Latest Uploaded Resume: {latest_resume['filename']} | Role: {latest_resume['inferred_role']} | Uploaded: {latest_resume['uploaded_at']}")
    else:
        print(" -> Latest Uploaded Resume: None yet (upload a resume in the UI to persist it)")
    if latest_app:
        cl_info = f" | Cover Letter: {latest_app['cover_letter_path']}" if latest_app["cover_letter_path"] else ""
        print(f" -> Latest DB Application: #{latest_app['id']} {latest_app['company']} | {latest_app['role']} ({round(latest_app['match_score'] * 100)}% - {latest_app['status']}){cl_info}")
    assert app_count > 0 and graph_count > 0, "SQLite integrity validation failed."
    print(" -> SQLite integrity checks: PASSED")

    # Load Live Resume & Initialize Shared Engines (loads SentenceTransformer & JobBERT once)
    matcher = SkillDecomposedMatcher()
    scraper = CareerPortalScraper(matcher=matcher)
    engine = AgenticLLMEngine()
    applier = AutomatedApplier()
    evaluator = EvaluatorMetrics(emb_handler=matcher.emb_handler)

    resume_name, resume_text, resume_source = load_live_resume(resume_path_arg)
    extracted_skills = sorted(list(matcher._extract_skills(resume_text)))
    profile = matcher.infer_profile_and_domain(resume_text)
    inferred_role = profile["role"]
    inferred_domain = profile["domain"]

    print(f"\n[LIVE RESUME LOADED]")
    print(f" -> Source: {resume_source} | File: {resume_name}")
    print(f" -> Inferred Role & Domain: {inferred_role} ({inferred_domain})")
    print(f" -> Extracted Resume Skills ({len(extracted_skills)}): {extracted_skills[:15]}")
    assert len(extracted_skills) > 0, "Failed to extract skills from live resume."

    # 2. LIVE JOB DISCOVERY FOR THE UPLOADED RESUME
    scraped_roles = []
    if use_saved_job and latest_app:
        print(f"\n[TEST 2] Using UI-selected saved application #{latest_app['id']} ({latest_app['company']} — {latest_app['role']})...")
        live_company = latest_app["company"]
        live_role = latest_app["role"]
        live_jd = latest_app["jd"]
        live_url = "https://careers.example.com/jobs/saved"
    else:
        print(f"\n[TEST 2] Scraping live jobs matching '{inferred_role}'...")
        scraped_roles = scraper.scrape_company_role_jobs(
            company="",
            role=inferred_role,
            resume_text=resume_text,
            parsed_skills=extracted_skills,
            max_results=10
        )
        if scraped_roles:
            print(f" -> Discovered {len(scraped_roles)} live jobs for '{inferred_role}':")
            for idx, role_item in enumerate(scraped_roles[:5]):
                print(f"   [{idx+1}] {role_item['company']} | {role_item['role']} ({role_item['source']})")
                print(f"       URL: {role_item['url']}")
                print(f"       Match: {role_item['match_percentage']}% | Ghost Risk: {role_item['ghost_report']['ghost_score']}%")
            top_job = scraped_roles[0]
            live_company = top_job["company"]
            live_role = top_job["role"]
            live_jd = top_job["jd"]
            live_url = top_job["url"]
        elif latest_app:
            # Resilient offline fallback using latest saved JD in database.db
            print(" -> Live job boards unreachable (offline). Using latest saved JD from database.db.")
            live_company = latest_app["company"]
            live_role = latest_app["role"]
            live_jd = latest_app["jd"]
            live_url = "https://careers.example.com/jobs/saved"
        else:
            raise RuntimeError("No live jobs scraped and no fallback JD in database.db.")

    # 3. LIVE MATCHING ENGINE, CORE VS PREFERRED & STRICT FILTERS
    print(f"\n[TEST 3] Evaluating Live Resume vs. Top Job ({live_company} — {live_role})...")
    match_report = matcher.compute_sdwm_match(resume_text, live_jd)
    cf = match_report["core_filter_report"]
    pr = match_report["preferred_ranking_report"]

    print(f" -> Cosine Similarity: {match_report['cosine_similarity']:.4f}")
    print(f" -> Recos Rank Similarity: {match_report['recos_similarity']:.4f}")
    print(f" -> SDWM Score: {match_report['sdwm_score']} | Final Match Score: {round(match_report['final_score'] * 100, 1)}%")
    print(f" -> Core Skills Matched: {match_report['core_skills_matched']}")
    print(f" -> Core Skills Missing: {match_report['core_skills_missing']}")
    print(f" -> Preferred Skills Matched: {match_report['preferred_skills_matched']}")
    print(f" -> Preferred Skills Missing: {match_report['preferred_skills_missing']}")
    jt = cf["job_title_alignment"]
    yoe = cf["years_of_experience"]
    edu = cf["education_credentials"]
    loc = cf["location_authorization"]
    print(
        f" -> Core Strict Filters: passed={cf['passed_all_strict_filters']} | "
        f"multiplier={cf['strict_multiplier']} | failed={cf['failed_filters']}"
    )
    print(f"    * Job Title Alignment: passed={jt['passed']} (Target: {jt['target_role']} vs Candidate: {jt['candidate_role']})")
    print(f"    * Years of Experience: passed={yoe['passed']} ({yoe['candidate_years']}y vs {yoe['required_years']}y req)")
    print(f"    * Education/Credentials: passed={edu['passed']} ({edu['detail']})")
    print(f"    * Location/Authorization: passed={loc['passed']} ({loc['detail']})")
    print(
        f" -> Preferred Ranking Signals: domain_overlap={pr['industry_domain_overlap']} | "
        f"prominence={round(pr['keyword_prominence_score'] * 100)}% | "
        f"outcome_backed={pr['outcome_backed_skills_count']} | "
        f"profile={pr['profile_activity_signals']}"
    )
    print(f" -> Counterfactual explanations generated: {len(match_report['counterfactuals'])}")
    for cf_item in match_report["counterfactuals"][:5]:
        print(f"    * Missing '{cf_item['skill']}' ({cf_item['impact_score']}): {cf_item['learning_resource_url']}")
    assert match_report["final_score"] >= 0.0, "SDWM matching engine failed."
    print(" -> Live matching & Core/Preferred classification: PASSED")

    # 4. LIVE 5-AGENT PIPELINE, ANONYMIZATION & APPLIER EMULATOR
    print("\n[TEST 4] Running Live 5-Agent Pipeline, Bias Check & Tailoring...")
    anon_out = engine.anonymize_resume(resume_text[:300])
    print(f" -> Anonymized resume preview: {anon_out[:120].replace(chr(10), ' ')}...")

    missing_skills = match_report["core_skills_missing"] + match_report["preferred_skills_missing"]
    pipeline_res = engine.run_agentic_pipeline(
        resume_text,
        live_jd,
        live_company,
        live_role,
        missing_skills=missing_skills,
        matched_core_skills=match_report["core_skills_matched"],
        matched_preferred_skills=match_report["preferred_skills_matched"]
    )
    print(f" -> Culture DNA Detected: {pipeline_res['culture_dna']}")
    print(f" -> AFLOW Optimal Template: {pipeline_res['optimal_template_used']}")
    print(f" -> Bias-ATS Fairness Delta: {pipeline_res['bias_report']['fairness_delta']}%")
    cl_preview = pipeline_res["cover_letter"][:220].replace("\n", " ")
    print(f" -> Cover Letter Preview ({len(pipeline_res['cover_letter'])} chars): {cl_preview}...")
    tailored_excerpt = pipeline_res["tailored_resume"][:300].replace("\n", " | ")
    print(f" -> Tailored Resume Excerpt: {tailored_excerpt}...")
    print(f" -> Tailor Agent Status: {pipeline_res['agents_log']['tailor_status']}")
    # Verify no missing skills (absent from the original resume) were fake-stuffed into tailored resume
    import re as _re
    tailored_low = pipeline_res["tailored_resume"].lower()
    resume_low = resume_text.lower()
    stuffed_skills = [
        s for s in missing_skills
        if not _re.search(r'\b' + _re.escape(s.lower()) + r'\b', resume_low)
        and _re.search(r'\b' + _re.escape(s.lower()) + r'\b', tailored_low)
    ]
    assert not stuffed_skills, f"Tailored resume fake-stuffed missing skills: {stuffed_skills}"
    print(" -> Truthful Tailoring Check (0 fake-stuffed missing skills): PASSED")
    assert len(pipeline_res["cover_letter"]) > 100, "Cover letter generator failed."
    assert len(pipeline_res["tailored_resume"]) > 100, "Tailored resume generator failed."

    scraped_single = scraper.fetch_job_details(live_url)
    print(f" -> Single-URL Ghost Risk Check ({scraped_single['company']}): {scraped_single['ghost_report']['ghost_score']}% ({scraped_single['ghost_report']['status']})")

    apply_res = applier.submit_application(
        company=live_company,
        role=live_role,
        cover_letter=pipeline_res["cover_letter"],
        resume_path=resume_name,
        url=live_url
    )
    assert apply_res["status"] == "success", "Playwright auto-applier simulator failed."
    print(f" -> Emulator submission status: {apply_res['status']} ({len(apply_res['logs'])} steps)")
    print(" -> Live Agentic & Automation pipeline: PASSED")

    # 5. LIVE EVALUATION METRICS (NO HARDCODED SCORES)
    print("\n[TEST 5] Computing Live Evaluation Metrics on Your Resume & Live Match...")
    if scraped_roles:
        pred_rel = [round(j["match_percentage"] / 20.0, 2) for j in scraped_roles[:5]]
        ideal_rel = sorted(pred_rel, reverse=True)
    else:
        pred_rel = [round(match_report["final_score"] * 5.0, 2)]
        ideal_rel = pred_rel
    ndcg = evaluator.calculate_ndcg_at_5(pred_rel, ideal_rel)

    geval = evaluator.run_geval_judge(resume_text, live_jd, pipeline_res["cover_letter"])
    resume_dim = evaluator.calculate_intrinsic_dimensionality(resume_text)
    resume_clarity = evaluator.calculate_clarity_score(resume_text)
    cl_dim = evaluator.calculate_intrinsic_dimensionality(pipeline_res["cover_letter"])
    cl_clarity = evaluator.calculate_clarity_score(pipeline_res["cover_letter"])

    with get_db_connection() as conn:
        rows = conn.execute("SELECT status FROM applications").fetchall()
    total_apps = len(rows)
    successful_apps = sum(1 for r in rows if r["status"] in ("matched", "scheduled", "applied", "got reply"))
    agent_eff = evaluator.calculate_agent_efficiency(successful_apps, total_apps, retries=0)

    print(f" -> Live Top-5 Ranking nDCG@5: {ndcg:.4f} (from scores {pred_rel})")
    print(
        f" -> Live G-Eval Judge: {geval['geval_index']}/5.0 ({geval['verdict']}) | "
        f"Rel={geval['relevance']}, Comp={geval['completeness']}, Coh={geval['coherence']}, Spec={geval['specificity']}"
    )
    print(f" -> Resume Intrinsic Dim: {resume_dim['intrinsic_dim']} | Robotic Index: {resume_dim['robotic_index']}% ({resume_dim['verdict']}) | Clarity: {resume_clarity['clarity_score']}/100 ({resume_clarity['verdict']})")
    print(f" -> Cover Letter Intrinsic Dim: {cl_dim['intrinsic_dim']} | Clarity: {cl_clarity['clarity_score']}/100 ({cl_clarity['verdict']})")
    print(f" -> Live DB GCR: {agent_eff['gcr_percentage']}% | MTR: {agent_eff['mtr_percentage']}% ({agent_eff['steps_taken']})")
    assert geval["geval_index"] > 0.0 and resume_dim["intrinsic_dim"] > 0.0
    print(" -> Live Evaluation metrics suite: PASSED")

    print_banner("All Live Pipelines Successfully Verified!")


if __name__ == "__main__":
    try:
        args = sys.argv[1:]
        use_saved = "--use-saved-job" in args
        path_args = [a for a in args if a != "--use-saved-job"]
        cli_arg = path_args[0] if path_args else None
        run_tests(cli_arg, use_saved_job=use_saved)
    except Exception as e:
        print(f"\n[FAILURE] Validation test suite threw an error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
