"""
Builds verified manual ground-truth annotations directly from stored SmartApply
project resumes and scraped job descriptions (never using model predictions)
and exports blind human-annotation templates for ongoing evaluation.
"""

import csv
import json
import os
import sqlite3

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(ROOT_DIR, "database.db")
ANNOTATIONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "annotations")

ALEX_CAPSTONE_RESUME = """Alex Mercer | Final Year B.Tech Computer Science Engineering
Email: alex.mercer@techligence.edu | GitHub: github.com/alexmercer | LinkedIn: linkedin.com/in/alexmercer

EDUCATION:
B.Tech in Computer Science and Engineering (AI & ML Specialization) - Tier-1 Technical University (2022-2026) - CGPA: 9.1/10

TECHNICAL SKILLS:
Core Programming: Python, JavaScript, TypeScript, C++, SQL, Java
Machine Learning & AI: PyTorch, TensorFlow, Scikit-Learn, Pandas, NumPy, HuggingFace, RAG, LangChain, SentenceTransformers
Backend & Cloud: FastAPI, Node.js, Express, PostgreSQL, MongoDB, Redis, Docker, Kubernetes, AWS (S3, EC2, Lambda), GCP
Web Technologies: React, Next.js, HTML5, CSS3, Tailwind CSS, Git, Linux/Bash

PROJECTS & WORK EXPERIENCE:
1. AI Job Application Automation & RAG Screening System (Senior Capstone Project):
   - Architected a multi-agent RAG pipeline using FastAPI, SQLite, and SentenceTransformers to evaluate resume alignment against job descriptions with 94% G-Eval accuracy.
   - Implemented Dual-ATS screening to measure fairness deltas and automated counterfactual explanation generation for skill gap remediation.
2. Machine Learning Intern at Scale AI (Summer 2025):
   - Optimized Transformer inference latency by 35% using PyTorch model quantization and CUDA kernel tuning.
   - Engineered automated data scraping and preprocessing pipelines handling over 500,000 daily records using BeautifulSoup and Pandas.
3. Cloud-Native E-Commerce Backend Engineering:
   - Designed microservices architecture deploying containerized Docker applications on Kubernetes clusters with CI/CD GitHub Actions.
   - Managed high-concurrency transactional database queries using PostgreSQL and Redis caching layers."""

JOHN_DOE_SWE_RESUME = """John Doe
Software Engineer & Technical Specialist
Email: john.doe@email.com | LinkedIn: linkedin.com/in/johndoe | GitHub: github.com/johndoe

PROFESSIONAL SUMMARY
Results-driven Software Engineer with 3+ years of experience building backend services, data processing pipelines, and AI-enabled applications. Proven track record in optimizing system latency and delivering scalable code in collaborative team environments.

TECHNICAL SKILLS
• Programming Languages: Python, SQL, Java, C++, JavaScript
• Frameworks & Tools: React, Git, Docker, REST APIs, Microservices, CI/CD
• Databases & Cloud: PostgreSQL, SQLite, AWS, Redis

PROFESSIONAL EXPERIENCE
Software Development Engineer | Tech Solutions Inc. (2022 - Present)
• Developed and maintained RESTful APIs using Python and SQL, handling 500K+ daily requests with 99.9% uptime.
• Optimized database indexing and query execution, reducing average retrieval latency by 28%.
• Collaborated with product managers and frontend developers to deliver modular features on agile sprints.

Junior Backend Developer | Innovate Data Corp (2021 - 2022)
• Built data ingestion pipelines to process structured and unstructured datasets for analytics reporting.
• Implemented automated unit and integration tests, increasing code coverage from 65% to 88%.

EDUCATION
Bachelor of Technology (B.Tech) in Computer Science & Engineering
University of Technology (Graduated 2021)"""

ALEX_FINTECH_RESUME = """Alex Mercer | Backend Software Engineer
Email: alex.mercer@example.com | LinkedIn: linkedin.com/in/alexmercer | Pune
SUMMARY: Java & Python Backend Engineer (2022 - Present, 4 years experience) building FinTech REST APIs.
SKILLS: Java, Spring Boot, Python, SQL, PostgreSQL, Docker, REST APIs, Git
EXPERIENCE:
- Engineered microservices in Java, Spring Boot, and Python serving 300k daily requests, cutting latency by 30%.
- Optimized PostgreSQL and SQL queries across payment pipelines.
EDUCATION: B.Tech in Computer Science & Engineering"""


def build_manual_ground_truth(output_path: str = None) -> str:
    """Writes verified manual ground-truth dataset from project resumes and DB JDs."""
    os.makedirs(ANNOTATIONS_DIR, exist_ok=True)
    if output_path is None:
        output_path = os.path.join(ANNOTATIONS_DIR, "manual_ground_truth.json")

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        res_36 = conn.execute("SELECT resume_text FROM uploaded_resumes WHERE id = 36").fetchone()["resume_text"]
        res_26 = conn.execute("SELECT resume_text FROM uploaded_resumes WHERE id = 26").fetchone()["resume_text"]

        jds_spec = [
            (
                64,
                "Software Engineering",
                [
                    "React", "TypeScript", "JavaScript", "HTML", "CSS", "Redux", "React Query",
                    "Java", "Spring", "Gradle", "Maven", "REST APIs", "Responsive Design",
                    "Agile", "Unit Testing", "Integration Testing", "Debugging", "GitHub Copilot",
                ],
                [
                    "WebSockets", "STOMP", "SSE", "AG-Grid", "Material UI", "Ant Design",
                    "Zustand", "CI/CD", "Automated Testing", "Financial Markets",
                    "Problem Solving", "Communication", "Collaboration",
                ],
            ),
            (
                55,
                "Cybersecurity",
                [
                    "Incident Response", "Cyber Security", "Root-Cause-Analysis",
                    "Digital Forensics", "Operating Systems", "Enterprise Networks",
                    "Threat Intelligence", "Information Security", "Problem Solving",
                    "Python", "JavaScript", "Java", "C#",
                ],
                ["AI", "Coordination", "Communication", "Collaboration"],
            ),
            (
                44,
                "Data Science / AI",
                [
                    "Data Science", "Machine Learning", "LLM", "Agentic AI", "NLP", "RAG",
                    "Semantic Search", "Python", "Software Engineering", "Testing", "CI/CD",
                    "Cloud", "Data Engineering", "APIs", "Databases", "Statistical Analysis",
                    "Time-Series", "Quantitative Analysis", "Observability",
                ],
                ["Communication", "Stakeholder Management", "Financial Markets", "Risk Management", "Analytics"],
            ),
            (
                43,
                "AI / Data Engineering",
                [
                    "Python", "SQL", "Generative AI", "LLM", "Prompt Engineering", "RAG",
                    "Embeddings", "Vector DBs", "Agentic AI", "Data Pipelines",
                    "Machine Learning", "APIs", "Microservices", "AWS", "Azure", "GCP",
                    "Docker", "Kubernetes", "Documentation", "Analytical Skills",
                ],
                [
                    "Java", "LangChain", "LangGraph", "CrewAI", "AutoGen", "OpenAI",
                    "Anthropic", "Gemini", "Bedrock", "Finance", "Communication",
                    "Collaboration", "Reinforcement Learning",
                ],
            ),
            (
                41,
                "FinTech / Engineering Management",
                [
                    "Java", "J2EE", "Spring Boot", "Spring Cloud", "Spring MVC",
                    "JavaScript", "Angular", "React.js", "jQuery", "Microservices",
                    "Distributed Systems", "Oracle", "PL/SQL", "NoSQL", "MongoDB",
                    "Cassandra", "Tibco EMS", "Kafka", "MQ", "JMS", "AWS", "GCP", "PCF",
                    "Agile", "Scrum", "CI/CD", "Jenkins", "GitHub", "Bitbucket",
                    "Perforce", "TCP/IP", "DNS", "TLS", "Unix", "Linux", "Leadership",
                    "Compliance",
                ],
                ["Communication", "Problem Solving", "UrbanCode", "Bamboo", "Monitoring"],
            ),
            (
                38,
                "Quantitative Finance",
                [
                    "Algorithmic Trading", "Fixed Income", "Interest Rate Swaps",
                    "Government Bonds", "Futures", "Object-Oriented Programming", "Java",
                    "Data Analysis", "Version Control", "Testing", "Compliance",
                    "Problem Solving",
                ],
                ["Communication", "Interpersonal Skills", "Collaboration", "AI"],
            ),
            (
                33,
                "Software Engineering",
                ["React.js", "Python", "AWS", "GCP", "Azure", "Software Development"],
                ["Communication"],
            ),
            (
                32,
                "Operations / Content Review",
                ["Communication", "Social Media", "Gmail", "Web Browsers"],
                ["Content Review"],
            ),
        ]

        docs = [
            {
                "doc_id": "resume_36_standard",
                "doc_type": "resume",
                "source": "database.uploaded_resumes#36",
                "domain": "Computer Engineering / AI & Web",
                "text": res_36,
                "gold_skills": [
                    "Python", "JavaScript", "React.js", "Node.js", "Express.js", "FastAPI",
                    "MongoDB", "PostgreSQL", "Docker", "Git", "C++", "Java", "DSA",
                    "Web Design", "Operating Systems", "Computer Networks",
                    "Object Oriented Programming", "LLM", "RAG", "LLaMA", "Ollama",
                    "SentenceTransformers", "FAISS", "ChromaDB", "Playwright", "SQLite",
                    "BeautifulSoup", "Next.js", "Three.js", "Blender", "Tailwind CSS",
                    "REST APIs", "Web Development", "DeepFace", "Qdrant", "pgvector",
                    "GCP", "Computer Vision", "UI/UX", "Deep Learning",
                ],
                "core_skills": [],
                "preferred_skills": [],
            },
            {
                "doc_id": "resume_26_jake_ryan",
                "doc_type": "resume",
                "source": "database.uploaded_resumes#26",
                "domain": "Software Engineering",
                "text": res_26,
                "gold_skills": [
                    "Java", "Python", "C", "C++", "SQL", "PostgreSQL", "JavaScript",
                    "HTML", "CSS", "R", "React", "Node.js", "Flask", "JUnit", "WordPress",
                    "Material-UI", "FastAPI", "Git", "Docker", "TravisCI",
                    "Google Cloud Platform", "VS Code", "Visual Studio", "PyCharm",
                    "IntelliJ", "Eclipse", "pandas", "NumPy", "Matplotlib", "REST API",
                    "Celery", "Redis", "OAuth", "Maven", "Continuous Delivery",
                    "Spigot API", "Troubleshooting",
                ],
                "core_skills": [],
                "preferred_skills": [],
            },
            {
                "doc_id": "resume_main_alex_capstone",
                "doc_type": "resume",
                "source": "main.py:parse_resume_fallback",
                "domain": "AI / Full-Stack Engineering",
                "text": ALEX_CAPSTONE_RESUME,
                "gold_skills": [
                    "Python", "JavaScript", "TypeScript", "C++", "SQL", "Java",
                    "PyTorch", "TensorFlow", "Scikit-Learn", "Pandas", "NumPy",
                    "HuggingFace", "RAG", "LangChain", "SentenceTransformers", "FastAPI",
                    "Node.js", "Express", "PostgreSQL", "MongoDB", "Redis", "Docker",
                    "Kubernetes", "AWS", "S3", "EC2", "Lambda", "GCP", "React",
                    "Next.js", "HTML5", "CSS3", "Tailwind CSS", "Git", "Linux", "Bash",
                    "SQLite", "CUDA", "BeautifulSoup", "Microservices", "CI/CD",
                    "GitHub Actions", "Quantization",
                ],
                "core_skills": [],
                "preferred_skills": [],
            },
            {
                "doc_id": "resume_main_john_swe",
                "doc_type": "resume",
                "source": "main.py:tailored_fallback",
                "domain": "Backend Engineering",
                "text": JOHN_DOE_SWE_RESUME,
                "gold_skills": [
                    "Python", "SQL", "Java", "C++", "JavaScript", "React", "Git",
                    "Docker", "REST APIs", "Microservices", "CI/CD", "PostgreSQL",
                    "SQLite", "AWS", "Redis", "Agile", "Unit Testing",
                    "Integration Testing", "Database Indexing", "Data Pipelines",
                ],
                "core_skills": [],
                "preferred_skills": [],
            },
            {
                "doc_id": "resume_verify_alex_fintech",
                "doc_type": "resume",
                "source": "verify.py:sample_text",
                "domain": "FinTech Backend",
                "text": ALEX_FINTECH_RESUME,
                "gold_skills": [
                    "Java", "Spring Boot", "Python", "SQL", "PostgreSQL",
                    "Docker", "REST APIs", "Git", "Microservices",
                ],
                "core_skills": [],
                "preferred_skills": [],
            },
        ]

        for app_id, domain, core, preferred in jds_spec:
            row = conn.execute("SELECT company, role, jd FROM applications WHERE id = ?", (app_id,)).fetchone()
            slug = row["company"].lower().replace(" ", "_")
            docs.append({
                "doc_id": f"jd_{app_id}_{slug}",
                "doc_type": "jd",
                "source": f"database.applications#{app_id} ({row['company']} - {row['role']})",
                "domain": domain,
                "text": row["jd"],
                "core_skills": core,
                "preferred_skills": preferred,
                "gold_skills": core + [p for p in preferred if p not in core],
            })
    finally:
        conn.close()

    payload = {
        "schema_version": "1.0",
        "annotation_protocol": (
            "Human gold-standard annotations read directly from SmartApply stored "
            "resumes and scraped JDs with zero model prediction pre-filling."
        ),
        "documents": docs,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return output_path


def export_annotation_templates(docs_for_template: list = None) -> tuple:
    """Creates blind CSV and JSON templates for multi-annotator Cohen's kappa labeling."""
    os.makedirs(ANNOTATIONS_DIR, exist_ok=True)
    csv_path = os.path.join(ANNOTATIONS_DIR, "annotation_template.csv")
    json_path = os.path.join(ANNOTATIONS_DIR, "annotation_template.json")

    if docs_for_template is None:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT id, company, role, jd FROM applications WHERE length(jd) > 400 ORDER BY id DESC LIMIT 10"
            ).fetchall()
            docs_for_template = [
                {
                    "doc_id": f"app_{r['id']}",
                    "doc_type": "jd",
                    "source": f"database.applications#{r['id']} ({r['company']} - {r['role']})",
                    "text_preview": r["jd"][:400],
                    "text": r["jd"],
                }
                for r in rows
            ]
        finally:
            conn.close()

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "doc_id", "doc_type", "source", "text_preview",
                "annotator_id", "gold_skills_pipe_sep",
                "core_skills_pipe_sep", "preferred_skills_pipe_sep", "notes",
            ],
        )
        writer.writeheader()
        for item in docs_for_template:
            writer.writerow({
                "doc_id": item["doc_id"],
                "doc_type": item["doc_type"],
                "source": item["source"],
                "text_preview": item.get("text_preview", item.get("text", "")[:400]),
                "annotator_id": "",
                "gold_skills_pipe_sep": "",
                "core_skills_pipe_sep": "",
                "preferred_skills_pipe_sep": "",
                "notes": "",
            })

    template_json = {
        "schema_version": "1.0",
        "instructions": (
            "Leave annotations empty prior to independent review. Do NOT inspect "
            "model predictions before completing gold_skills, core_skills, and preferred_skills."
        ),
        "documents": [
            {
                "doc_id": item["doc_id"],
                "doc_type": item["doc_type"],
                "source": item["source"],
                "domain": "",
                "text": item["text"],
                "gold_skills": [],
                "core_skills": [],
                "preferred_skills": [],
            }
            for item in docs_for_template
        ],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(template_json, f, indent=2, ensure_ascii=False)

    return csv_path, json_path


if __name__ == "__main__":
    gt_path = build_manual_ground_truth()
    c_path, j_path = export_annotation_templates()
    print(f"Generated ground truth: {gt_path}")
    print(f"Generated blind templates: {c_path}, {j_path}")
