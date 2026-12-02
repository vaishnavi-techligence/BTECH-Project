// State management
let currentResumeText = "";
let currentJdText = "";
let currentUploadedSkills = [];
let applicationsList = [];

// DOM elements
const loadingOverlay = document.getElementById("loading-overlay");

// --- JWT AUTHENTICATION INTERCEPTOR ---
const originalFetch = window.fetch;
window.fetch = async function() {
    let [resource, config] = arguments;
    
    // Check if the URL needs auth (most /api endpoints)
    if (typeof resource === 'string' && resource.startsWith('/api') && !resource.includes('/api/login') && !resource.includes('/api/register')) {
        const token = localStorage.getItem("jwt_token");
        if (!token) {
            document.getElementById("auth-overlay").style.display = "flex";
            throw new Error("Authentication required");
        }
        
        config = config || {};
        config.headers = config.headers || {};
        
        // If config.headers is a Headers object, we need to append
        if (config.headers instanceof Headers) {
            config.headers.append("Authorization", `Bearer ${token}`);
        } else {
            config.headers["Authorization"] = `Bearer ${token}`;
        }
    }
    
    try {
        const response = await originalFetch(resource, config);
        if (response.status === 401) {
            // Token expired or invalid
            handleLogout();
            throw new Error("Session expired. Please login again.");
        }
        return response;
    } catch (e) {
        throw e;
    }
};

// --- AUTH UI LOGIC ---
function switchAuthTab(tab) {
    document.getElementById("tab-login-btn").classList.remove("active");
    document.getElementById("tab-register-btn").classList.remove("active");
    document.getElementById("auth-login-form").style.display = "none";
    document.getElementById("auth-register-form").style.display = "none";
    document.getElementById("auth-error-msg").style.display = "none";
    document.getElementById("auth-success-msg").style.display = "none";
    
    if (tab === 'login') {
        document.getElementById("tab-login-btn").classList.add("active");
        document.getElementById("auth-login-form").style.display = "block";
    } else {
        document.getElementById("tab-register-btn").classList.add("active");
        document.getElementById("auth-register-form").style.display = "block";
    }
}

async function handleLogin() {
    const user = document.getElementById("login-username").value;
    const pass = document.getElementById("login-password").value;
    const errorEl = document.getElementById("auth-error-msg");
    errorEl.style.display = "none";
    
    if (!user || !pass) {
        errorEl.innerText = "Please enter username and password.";
        errorEl.style.display = "block";
        return;
    }
    
    const formData = new URLSearchParams();
    formData.append("username", user);
    formData.append("password", pass);
    
    try {
        const res = await originalFetch("/api/login", {
            method: "POST",
            headers: { "Content-Type": "application/x-www-form-urlencoded" },
            body: formData
        });
        
        if (!res.ok) {
            const data = await res.json();
            throw new Error(data.detail || "Login failed");
        }
        
        const data = await res.json();
        localStorage.setItem("jwt_token", data.access_token);
        document.getElementById("auth-overlay").style.display = "none";
        refreshDashboardData();
    } catch (e) {
        errorEl.innerText = e.message;
        errorEl.style.display = "block";
    }
}

async function handleRegister() {
    const user = document.getElementById("register-username").value;
    const pass = document.getElementById("register-password").value;
    const errorEl = document.getElementById("auth-error-msg");
    const successEl = document.getElementById("auth-success-msg");
    errorEl.style.display = "none";
    successEl.style.display = "none";
    
    if (!user || !pass) {
        errorEl.innerText = "Please choose a username and password.";
        errorEl.style.display = "block";
        return;
    }
    
    try {
        const res = await originalFetch("/api/register", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ username: user, password: pass })
        });
        
        if (!res.ok) {
            const data = await res.json();
            throw new Error(data.detail || "Registration failed");
        }
        
        successEl.innerText = "Registration successful! You can now sign in.";
        successEl.style.display = "block";
        setTimeout(() => switchAuthTab('login'), 1500);
    } catch (e) {
        errorEl.innerText = e.message;
        errorEl.style.display = "block";
    }
}

function handleLogout() {
    localStorage.removeItem("jwt_token");
    document.getElementById("auth-overlay").style.display = "flex";
}

document.addEventListener("DOMContentLoaded", () => {
    if (!localStorage.getItem("jwt_token")) {
        document.getElementById("auth-overlay").style.display = "flex";
    } else {
        document.getElementById("auth-overlay").style.display = "none";
        refreshDashboardData();
    }
});

// TAB NAVIGATOR
function switchTab(tabId, el) {
    // Switch Active Tab links
    document.querySelectorAll(".nav-item").forEach(item => item.classList.remove("active"));
    el.classList.add("active");

    // Switch Content Panels
    document.querySelectorAll(".tab-content").forEach(content => content.classList.remove("active"));
    const targetTab = document.getElementById(tabId);
    targetTab.classList.add("active");

    // Alter page title/subtitles
    const title = document.getElementById("main-title");
    const subtitle = document.getElementById("main-subtitle");
    
    if (tabId === "tab-dashboard") {
        title.innerText = "Intelligence Diagnostic Hub";
        subtitle.innerText = "RAG alignment ratios, agent performance matrices, and multi-agent queue metrics.";
    } else if (tabId === "tab-kanban") {
        title.innerText = "Executive Kanban Pipeline";
        subtitle.innerText = "Interactive application tracking synchronized in real-time with SQLite database.";
    } else if (tabId === "tab-rag") {
        title.innerText = "Multi-Agent RAG Matcher Studio";
        subtitle.innerText = "Skill-decomposed weighted alignment, Dual-ATS anonymization, and learning gap recommendations.";
    } else if (tabId === "tab-scheduler") {
        title.innerText = "Chronological Queue Scheduler";
        subtitle.innerText = "Mid-week optimal time windows aligned with historical recruiting peak response rates.";
    } else if (tabId === "tab-graph") {
        title.innerText = "Career Mobility Trajectory Graph";
        subtitle.innerText = "Deep co-occurrence analytics mapping standard role-to-role engineering transitions.";
    } else if (tabId === "tab-crawler") {
        title.innerText = "Online Job Crawler & Evaluation Studio";
        subtitle.innerText = "Crawl public developer boards, scrape active descriptions, and evaluate match ratios in real-time.";
    }
}

// RESTORE/SYNC DATA
async function refreshDashboardData() {
    try {
        const response = await fetch("/api/get-applications");
        applicationsList = await response.json();
        
        populateKanbanBoard();
        populateSchedulerTable();
        
        const analyticsRes = await fetch("/api/get-analytics");
        const analytics = await analyticsRes.json();
        updateAnalyticsUI(analytics);
        
        const graphRes = await fetch("/api/get-knowledge-graph");
        const graphData = await graphRes.json();
        renderMobilityGraph(graphData);
    } catch (e) {
        console.error("Failed to sync live data:", e);
    }
}

// 1. UPDATE OVERVIEW PANEL
function updateAnalyticsUI(data) {
    document.getElementById("stat-total-jobs").innerText = data.total_jobs;
    document.getElementById("stat-gcr").innerText = `${data.gcr_percentage}%`;
    document.getElementById("stat-mtr").innerText = `${data.mtr_percentage}%`;
    document.getElementById("stat-geval").innerText = `${data.average_geval_judge_score}/5.0`;

    // Populate AFLOW Performance Bar Chart
    const aflowChart = document.getElementById("aflow-bar-chart");
    aflowChart.innerHTML = "";
    
    const colors = ["var(--primary-glow)", "var(--accent-purple)", "var(--accent-emerald)"];
    
    // Default mock bar heights if prompt logs are very small
    const mockRates = [
        { template: "Aggressive Metrics", rate: 82.5 },
        { template: "Humble Learner", rate: 41.2 },
        { template: "Direct Value Proposer", rate: 68.4 }
    ];
    
    const rates = data.prompt_performance && data.prompt_performance.length > 0 
        ? data.prompt_performance 
        : mockRates;
        
    rates.forEach((r, idx) => {
        const rateVal = r.rate || r.rate === 0 ? r.rate : 50;
        const color = colors[idx % colors.length];
        
        const barContainer = document.createElement("div");
        barContainer.style.flex = "1";
        barContainer.style.display = "flex";
        barContainer.style.flexDirection = "column";
        barContainer.style.alignItems = "center";
        barContainer.style.height = "100%";
        barContainer.style.justifyContent = "flex-end";
        
        const rateText = document.createElement("div");
        rateText.innerText = `${rateVal}%`;
        rateText.style.fontSize = "0.78rem";
        rateText.style.fontWeight = "600";
        rateText.style.marginBottom = "0.4rem";
        rateText.style.color = "var(--text-primary)";
        
        const bar = document.createElement("div");
        bar.style.width = "46px";
        bar.style.height = `0%`;
        bar.style.background = `linear-gradient(180deg, ${color} 0%, rgba(56, 189, 248, 0.15) 100%)`;
        bar.style.borderRadius = "8px 8px 0 0";
        bar.style.borderTop = `2px solid ${color}`;
        bar.style.boxShadow = `0 0 20px ${color}44`;
        bar.style.transition = "height 1.2s cubic-bezier(0.16, 1, 0.3, 1)";
        
        barContainer.appendChild(rateText);
        barContainer.appendChild(bar);
        aflowChart.appendChild(barContainer);
        
        // Trigger animation
        setTimeout(() => {
            bar.style.height = `${rateVal}%`;
        }, 100);
    });
}

// 2. PARSE RESUME ACTIONS
async function handleResumeUpload(event) {
    const file = event.target.files[0];
    if (!file) return;

    const statusEl = document.getElementById("file-upload-status");
    statusEl.innerText = `Uploading ${file.name}...`;

    const formData = new FormData();
    formData.append("file", file);

    try {
        const res = await fetch("/api/parse-resume", {
            method: "POST",
            body: formData
        });
        
        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || "Parse failure");
        }
        
        const data = await res.json();
        currentResumeText = data.full_text;
        currentUploadedSkills = data.parsed_skills;
        
        const prof = data.inferred_profile || {};
        const lvlStr = prof.career_level_label ? ` • Level: ${prof.career_level_label}` : "";
        document.getElementById("resume-text").value = data.full_text;
        statusEl.innerText = `Successfully parsed ${file.name} (${data.parsed_skills.length} skills detected${lvlStr})`;
        statusEl.style.color = "var(--accent-emerald)";

        // Suggest primary level-appropriate role cleanly if role input is blank
        const roleInputEl = document.getElementById("jd-role");
        if (roleInputEl && !roleInputEl.value.trim() && prof.role) {
            roleInputEl.value = prof.role;
        }
        
        // Display extracted skills & recommended level-appropriate role suggestions
        const skillsContainer = document.getElementById("extracted-skills-container");
        const suggestedRolesHtml = (prof.suggested_roles && prof.suggested_roles.length > 0)
            ? `<div style="width:100%; display:flex; flex-wrap:wrap; align-items:center; gap:0.35rem; margin-bottom:0.25rem;">
                <span style="font-size:0.72rem; font-weight:700; color:var(--accent-emerald);">Suggested Roles (${escapeHtml(prof.career_level_label || 'Auto')}):</span>
                ${prof.suggested_roles.slice(0, 4).map(r => `<button type="button" onclick="document.getElementById('jd-role').value='${escapeHtml(r).replace(/'/g, "\\'")}';" style="cursor:pointer; font-size:0.71rem; background:rgba(16,185,129,0.12); color:#6ee7b7; border:1px solid rgba(16,185,129,0.35); padding:0.12rem 0.5rem; border-radius:999px; font-weight:600;">${escapeHtml(r)}</button>`).join('')}
               </div>`
            : "";
        if ((data.parsed_skills && data.parsed_skills.length > 0) || suggestedRolesHtml) {
            skillsContainer.innerHTML = suggestedRolesHtml + (data.parsed_skills || []).map(s => 
                `<span style="font-size:0.75rem; background:rgba(56,189,248,0.1); color:var(--primary-glow); border:1px solid rgba(56,189,248,0.3); padding:0.15rem 0.6rem; border-radius:12px; font-weight:600;">${s}</span>`
            ).join('');
            skillsContainer.style.display = "flex";
        } else {
            skillsContainer.style.display = "none";
        }
    } catch (e) {
        statusEl.innerText = `Upload failed: ${e.message}`;
        statusEl.style.color = "var(--accent-rose)";
    }
}

// 3. JOB SCRAPING (Supports both direct job links and career portal URL + role lookup)
function renderScrapeStatusBanner({ available, company, role, url, message, referenceOnly = false, jdOrigin = "", jdSource = "" }) {
    const banner = document.getElementById("scrape-status-banner");
    if (!banner) return;

    if (!available) {
        banner.style.display = "block";
        banner.style.background = "rgba(244, 63, 94, 0.08)";
        banner.style.border = "1px solid rgba(244, 63, 94, 0.3)";
        banner.style.color = "var(--accent-rose)";
        banner.innerHTML = `
          <div style="display:flex; align-items:flex-start; gap:0.55rem;">
            <i class="fa-solid fa-circle-exclamation" style="margin-top:0.15rem;"></i>
            <div>
              <strong>Role Not Available:</strong> ${escapeHtml(message || "No matching open role found on this career portal.")}
            </div>
          </div>
        `;
        return;
    }

    if (referenceOnly || !url) {
        const isWebFallback = jdOrigin === "external_web_role_jd" || /web scraped jd/i.test(jdSource || "");
        banner.style.display = "block";
        banner.style.background = "rgba(245, 158, 11, 0.08)";
        banner.style.border = "1px solid rgba(245, 158, 11, 0.3)";
        banner.style.color = "var(--text-primary)";
        const headingText = isWebFallback
            ? `Web Scraped JD Loaded for Same Role (Unavailable on ${company} Portal)`
            : `Scraped JD Loaded (No Apply Link): ${company} — ${role}`;
        const subText = isWebFallback
            ? `No matching posting was available on ${company}'s career page. Matched your resume against a real public JD for '${role}' scraped from the web (no direct apply link to ${company}).`
            : "Direct career portal application link is unavailable (portal restricts scraping). Resume matching and pipeline analysis work normally using this JD.";
        const sourceLabel = isWebFallback ? "External Web JD Source (Same Role)" : "Scraped JD Source";
        const sourceHtml = url
            ? `<div style="font-size:0.74rem; color:var(--text-secondary); margin-top:0.25rem; word-break:break-all; font-family:var(--font-mono, monospace);">${sourceLabel}: <a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer" style="color:var(--primary-glow);">${escapeHtml(url)}</a></div>`
            : "";
        banner.innerHTML = `
          <div style="display:flex; align-items:flex-start; gap:0.55rem;">
            <i class="fa-solid fa-circle-info" style="color:var(--accent-amber); margin-top:0.15rem;"></i>
            <div>
              <strong style="color:var(--accent-amber);">${escapeHtml(headingText)}</strong>
              <div style="font-size:0.76rem; color:var(--text-secondary); margin-top:0.2rem;">
                ${escapeHtml(subText)}
              </div>
              ${sourceHtml}
            </div>
          </div>
        `;
        return;
    }

    banner.style.display = "block";
    banner.style.background = "rgba(16, 185, 129, 0.08)";
    banner.style.border = "1px solid rgba(16, 185, 129, 0.3)";
    banner.style.color = "var(--text-primary)";
    banner.innerHTML = `
      <div style="display:flex; flex-direction:column; gap:0.35rem;">
        <div style="display:flex; align-items:center; justify-content:space-between; gap:0.6rem; flex-wrap:wrap;">
          <span style="color:var(--accent-emerald); font-weight:700;">
            <i class="fa-solid fa-circle-check"></i> Synced Official Role: ${escapeHtml(company)} — ${escapeHtml(role)}
          </span>
          <a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer" style="color:var(--primary-glow); font-weight:600; text-decoration:none; display:inline-flex; align-items:center; gap:0.35rem;">
            <i class="fa-solid fa-arrow-up-right-from-square"></i> Open Job Page
          </a>
        </div>
        <div style="font-size:0.75rem; color:var(--text-secondary); word-break:break-all; font-family:var(--font-mono, monospace);">
          Direct Link: <a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer" style="color:var(--primary-glow);">${escapeHtml(url)}</a>
        </div>
      </div>
    `;
}

async function triggerJobScraping() {
    const url = (document.getElementById("jd-url").value || "").trim();
    const role = (document.getElementById("jd-role").value || "").trim();
    const company = (document.getElementById("jd-company").value || "").trim();
    const resumeText = (document.getElementById("resume-text").value || "").trim();

    if (!url || (!url.includes(".") && !url.startsWith("http"))) {
        if (!company && url) {
            document.getElementById("jd-company").value = url;
            document.getElementById("jd-url").value = "";
        }
        if (company || url) {
            await triggerTop10CompanyScrape();
            if (allTop10Jobs && allTop10Jobs.length > 0) {
                loadTop10JobIntoForm(0);
            }
            return;
        }
        alert("Please provide a valid career portal URL or a company name.");
        return;
    }

    const scrapeBtn = document.querySelector('[onclick="triggerJobScraping()"]');
    const originalHtml = scrapeBtn.innerHTML;
    scrapeBtn.innerText = "Fetching...";
    scrapeBtn.disabled = true;

    try {
        const res = await fetch("/api/scrape-job", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ url: url, role: role, company: company, resume_text: resumeText })
        });

        const data = await res.json();
        const ghostCard = document.getElementById("result-ghost-card");
        const ghostScoreEl = document.getElementById("result-ghost-score");
        const ghostIndicatorEl = document.getElementById("result-ghost-indicator");

        if (data.available === false) {
            document.getElementById("jd-text").value = "";
            currentJdText = "";
            if (ghostCard) ghostCard.style.display = "none";
            renderScrapeStatusBanner({
                available: false,
                company: data.company,
                role: data.role,
                url: data.url || url,
                message: data.message
            });
            const container = document.getElementById("top10-jobs-container");
            const listEl = document.getElementById("top10-jobs-list");
            if (container && listEl) {
                container.style.display = "block";
                listEl.innerHTML = `<div style="text-align:center; padding: 1.5rem; color:var(--text-secondary);">${escapeHtml(data.message || "No matching open role found on this career portal.")}</div>`;
                document.getElementById("top10-load-more").style.display = "none";
                document.getElementById("top10-status-text").innerText = "0 matching roles found";
            }
            return;
        }

        const resolvedUrl = data.url || url;
        document.getElementById("jd-url").value = resolvedUrl;
        document.getElementById("jd-company").value = data.company || company;
        document.getElementById("jd-role").value = data.role || role;
        document.getElementById("jd-text").value = data.jd || "";

        currentJdText = data.jd || "";

        renderScrapeStatusBanner({
            available: true,
            company: data.company || company,
            role: data.role || role,
            url: resolvedUrl
        });

        if (Array.isArray(data.matching_jobs) && data.matching_jobs.length > 0) {
            allTop10Jobs = data.matching_jobs;
            top10CurrentPage = 1;
            const container = document.getElementById("top10-jobs-container");
            const listEl = document.getElementById("top10-jobs-list");
            if (container && listEl) {
                container.style.display = "block";
                listEl.innerHTML = "";
                renderTop10JobsBatch();
                document.getElementById("top10-status-text").innerText =
                    `Found ${data.matching_jobs.length} matching role(s) on ${data.company || 'Portal'}`;
            }
        }

        if (data.ghost_report) {
            renderPipelineGhostCard(data.ghost_report, data.company || company, data.role || role);
        } else if (ghostCard) {
            ghostCard.style.display = "none";
        }
    } catch (e) {
        alert("Error scraping URL: " + e.message);
    } finally {
        scrapeBtn.innerHTML = originalHtml;
        scrapeBtn.disabled = false;
    }
}

let currentPipelineGhostReport = null;
let currentPipelineGhostMeta = { company: "", role: "" };

function getGhostRiskPalette(score) {
    if (score >= 60.0) {
        return { color: "var(--accent-rose)", bg: "rgba(244, 63, 94, 0.10)", border: "rgba(244, 63, 94, 0.30)", badge: "High Risk" };
    }
    if (score >= 35.0) {
        return { color: "var(--accent-amber)", bg: "rgba(245, 158, 11, 0.10)", border: "rgba(245, 158, 11, 0.30)", badge: "Moderate Risk" };
    }
    return { color: "var(--accent-emerald)", bg: "rgba(16, 185, 129, 0.08)", border: "rgba(16, 185, 129, 0.28)", badge: "Low Risk" };
}

function renderPipelineGhostCard(ghostReport, company = "", role = "") {
    const ghostCard = document.getElementById("result-ghost-card");
    const ghostTitleEl = document.getElementById("result-ghost-title");
    const ghostIndicatorEl = document.getElementById("result-ghost-indicator");
    if (!ghostCard) return;

    if (!ghostReport || typeof ghostReport.ghost_score !== "number") {
        currentPipelineGhostReport = null;
        ghostCard.style.display = "none";
        return;
    }

    currentPipelineGhostReport = ghostReport;
    currentPipelineGhostMeta = { company: company || "", role: role || "" };
    const pal = getGhostRiskPalette(ghostReport.ghost_score);
    ghostCard.style.display = "block";
    ghostCard.style.background = pal.bg;
    ghostCard.style.border = `1px solid ${pal.border}`;
    if (ghostTitleEl) {
        ghostTitleEl.style.color = pal.color;
        ghostTitleEl.innerHTML = `<i class="fa-solid fa-ghost"></i> ${escapeHtml(ghostReport.status || pal.badge)} (<span id="result-ghost-score">${ghostReport.ghost_score}%</span>)`;
    }
    if (ghostIndicatorEl) {
        const text = ghostReport.risk_summary || (ghostReport.indicators || []).join(" | ");
        ghostIndicatorEl.innerText = text;
    }
}

function openPipelineGhostModal() {
    if (currentPipelineGhostReport) {
        openGhostRiskModal(currentPipelineGhostReport, currentPipelineGhostMeta.company, currentPipelineGhostMeta.role);
    }
}

function openGhostRiskModal(ghostReport, company = "", role = "") {
    const overlay = document.getElementById("ghost-detail-modal-overlay");
    const bodyEl = document.getElementById("ghost-modal-body");
    const titleEl = document.getElementById("ghost-modal-title");
    const subEl = document.getElementById("ghost-modal-subtitle");
    const iconBox = document.getElementById("ghost-modal-icon-box");
    if (!overlay || !bodyEl || !ghostReport) return;

    const score = typeof ghostReport.ghost_score === "number" ? ghostReport.ghost_score : 0;
    const pal = getGhostRiskPalette(score);
    if (titleEl) {
        titleEl.innerText = `Ghost-Job Risk: ${score}% (${ghostReport.status || pal.badge})`;
    }
    if (subEl) {
        const metaParts = [company, role].filter(Boolean);
        const ageText = ghostReport.age_days !== null && ghostReport.age_days !== undefined && ghostReport.age_days >= 0
            ? `Posting Age: ${ghostReport.age_days} days (${ghostReport.age_source || 'Portal'})`
            : `Posting Age: ${ghostReport.age_source || 'Undisclosed on Portal'}`;
        subEl.innerText = `${metaParts.length ? metaParts.join(" — ") + "  |  " : ""}${ageText}`;
    }
    if (iconBox) {
        iconBox.style.background = pal.bg;
        iconBox.style.color = pal.color;
    }

    const params = Array.isArray(ghostReport.parameters) ? ghostReport.parameters : [];
    const paramsHtml = params.length > 0
        ? params.map(p => {
            const ppal = getGhostRiskPalette(p.score);
            return `
              <div style="background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08); border-left: 3px solid ${ppal.color}; border-radius: 10px; padding: 0.8rem 0.95rem;">
                <div style="display:flex; justify-content:space-between; align-items:center; gap:0.6rem; flex-wrap:wrap; margin-bottom:0.4rem;">
                  <div style="display:flex; align-items:center; gap:0.45rem; flex-wrap:wrap;">
                    <span style="font-size:0.86rem; font-weight:700; color:var(--text-primary);">${escapeHtml(p.name)}</span>
                    <span style="font-size:0.68rem; color:var(--text-secondary); background:rgba(255,255,255,0.06); padding:0.1rem 0.45rem; border-radius:999px;">Weight: ${escapeHtml(p.weight)}</span>
                  </div>
                  <div style="display:flex; align-items:center; gap:0.45rem;">
                    <span style="font-size:0.72rem; font-weight:700; color:${ppal.color}; background:${ppal.bg}; border:1px solid ${ppal.border}; padding:0.12rem 0.5rem; border-radius:999px;">${escapeHtml(p.status)} • ${p.score}/100</span>
                    <span style="font-size:0.72rem; color:var(--text-secondary); font-family:var(--font-mono, monospace);">+${p.contribution}% risk</span>
                  </div>
                </div>
                <div style="width:100%; height:6px; background:rgba(255,255,255,0.06); border-radius:999px; overflow:hidden; margin-bottom:0.45rem;">
                  <div style="width:${Math.min(100, Math.max(2, p.score))}%; height:100%; background:${ppal.color}; border-radius:999px;"></div>
                </div>
                <div style="font-size:0.78rem; color:var(--text-secondary); line-height:1.45;">${escapeHtml(p.signal)}</div>
              </div>
            `;
        }).join("")
        : `<div style="font-size:0.82rem; color:var(--text-secondary);">Detailed parameter scores unavailable for this legacy entry.</div>`;

    const indicatorsList = (ghostReport.indicators || []).map(ind => `<li>${escapeHtml(ind)}</li>`).join("");

    bodyEl.innerHTML = `
      <div style="background:${pal.bg}; border:1px solid ${pal.border}; border-radius:12px; padding:0.95rem 1.1rem;">
        <div style="font-size:0.76rem; text-transform:uppercase; letter-spacing:0.5px; font-weight:700; color:${pal.color}; margin-bottom:0.3rem;">What This Risk Means</div>
        <div style="font-size:0.86rem; color:var(--text-primary); line-height:1.5;">${escapeHtml(ghostReport.risk_summary || ghostReport.status || "")}</div>
        ${indicatorsList ? `<ul style="margin:0.55rem 0 0 1.1rem; padding:0; font-size:0.8rem; color:var(--text-secondary); line-height:1.5;">${indicatorsList}</ul>` : ""}
      </div>
      <div>
        <div style="font-size:0.86rem; font-weight:700; color:var(--text-primary); margin-bottom:0.55rem;">Parameters Evaluated (${params.length} Risk Factors)</div>
        <div style="display:flex; flex-direction:column; gap:0.65rem;">${paramsHtml}</div>
      </div>
    `;
    overlay.style.display = "flex";
}

function closeGhostRiskModal() {
    const overlay = document.getElementById("ghost-detail-modal-overlay");
    if (overlay) overlay.style.display = "none";
}

// 3b. DYNAMIC COMPANY & ROLE SCRAPER & RESUME MATCHER
let currentTop10Jobs = [];
let allTop10Jobs = [];
let top10CurrentPage = 1;
const TOP10_PAGE_SIZE = 10;

async function triggerTop10CompanyScrape() {
    const companyQuery = (document.getElementById("jd-company").value || "").trim();
    const roleQuery = (document.getElementById("jd-role").value || "").trim();
    const resumeText = (document.getElementById("resume-text").value || "").trim();
    const careerUrl = (document.getElementById("jd-url").value || "").trim();

    const btn = document.querySelector('[onclick="triggerTop10CompanyScrape()"]');
    const origHtml = btn.innerHTML;
    
    const targetLabel = companyQuery ? `${companyQuery} (${roleQuery || 'Roles'})` : (roleQuery || "Top Companies");
    btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin" style="color:var(--primary-glow);"></i> Scraping Live Job Portals for ${escapeHtml(targetLabel)}...`;
    btn.disabled = true;

    try {
        const res = await fetch("/api/scrape-top-10-companies", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                company_query: companyQuery,
                role_query: roleQuery,
                resume_text: resumeText,
                custom_skills: typeof currentUploadedSkills !== 'undefined' ? currentUploadedSkills : [],
                career_url: careerUrl
            })
        });

        if (!res.ok) throw new Error("Failed to scrape live company listings.");
        const data = await res.json();
        allTop10Jobs = data.jobs;
        top10CurrentPage = 1;

        const container = document.getElementById("top10-jobs-container");
        const listEl = document.getElementById("top10-jobs-list");
        container.style.display = "block";
        listEl.innerHTML = "";

        if (allTop10Jobs.length === 0) {
            const targetHint = companyQuery ? ` for '${escapeHtml(roleQuery || 'All')}' at ${escapeHtml(companyQuery)}` : "";
            listEl.innerHTML = `<div style="text-align:center; padding: 2rem; color:var(--text-secondary);">No direct public job postings found${targetHint}. The portal may have no matching open roles or may require login/anti-bot verification — try broadening the role or pasting a direct job URL above.</div>`;
            document.getElementById("top10-load-more").style.display = "none";
            document.getElementById("top10-status-text").innerText = "0 matching roles found";
            return;
        }

        renderTop10JobsBatch();

        // Automatically sync the top matched job's direct role URL and exact website JD into the form
        if ((companyQuery || careerUrl) && allTop10Jobs.length > 0) {
            loadTop10JobIntoForm(0);
        }

        const filterSummary = companyQuery ? `'${roleQuery || 'All'}' at ${companyQuery}` : `'${roleQuery || 'Roles'}' across Top Enterprises`;
        document.getElementById("top10-status-text").innerText = `Scraped ${data.jobs.length} matching listings for ${filterSummary}`;
    } catch (e) {
        alert("Scraping error: " + e.message);
    } finally {
        btn.innerHTML = origHtml;
        btn.disabled = false;
    }
}

// Shared helper to escape HTML entities safely in skill badges
function escapeHtml(text) {
    return String(text)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
}

// Render Core vs Preferred skill badges for job cards (compact) and pipeline readout (detailed)
function buildSkillGroupsHtml(matchResults, { compact = false, maxPerGroup = 5 } = {}) {
    const coreMatched = (matchResults && matchResults.core_skills_matched) || [];
    const coreMissing = (matchResults && matchResults.core_skills_missing) || [];
    const prefMatched = (matchResults && matchResults.preferred_skills_matched) || [];
    const prefMissing = (matchResults && matchResults.preferred_skills_missing) || [];

    const renderGroup = (title, weightLabel, matched, missing, isCore) => {
        const mList = compact ? matched.slice(0, maxPerGroup) : matched;
        const gList = compact ? missing.slice(0, maxPerGroup) : missing;
        const suffix = isCore ? "Core" : "Preferred";
        const matchedClass = isCore ? "matched" : "preferred-matched";
        const missingClass = isCore ? "missing" : "preferred-missing";
        const matchedIcon = isCore ? "fa-square-check" : "fa-circle-check";
        const missingIcon = isCore ? "fa-triangle-exclamation" : "fa-circle-xmark";

        if (compact && mList.length === 0 && gList.length === 0) {
            return "";
        }

        const badges = [
            ...mList.map(s => `<span class="skill-badge ${matchedClass}" style="${compact ? 'font-size:0.73rem; padding:0.2rem 0.55rem;' : ''}"><i class="fa-solid ${matchedIcon}"></i> ${escapeHtml(s)} (${suffix})</span>`),
            ...gList.map(s => `<span class="skill-badge ${missingClass}" style="${compact ? 'font-size:0.73rem; padding:0.2rem 0.55rem;' : ''}"><i class="fa-solid ${missingIcon}"></i> ${escapeHtml(s)} (${suffix})</span>`)
        ].join("");

        const emptyNote = `<span style="font-size:0.8rem; color:var(--text-muted);">No ${suffix.toLowerCase()} skills specified in this JD.</span>`;

        if (compact) {
            return `<div style="display:flex; flex-wrap:wrap; gap:0.4rem; align-items:center;">
                <span style="font-size:0.73rem; font-weight:700; color:var(--text-secondary); margin-right:0.2rem;">${title}:</span>
                ${badges}
            </div>`;
        }

        return `<div class="skill-group">
            <div class="skill-group-header">
                <span>${title}</span>
                <span style="color:${isCore ? 'var(--accent-emerald)' : 'var(--primary-glow)'};">${weightLabel} • ${matched.length}/${matched.length + missing.length} Matched</span>
            </div>
            <div class="skills-badge-container">${badges || emptyNote}</div>
        </div>`;
    };

    const coreHtml = renderGroup("Core Skills (Mandatory)", "70% Weight", coreMatched, coreMissing, true);
    const prefHtml = renderGroup("Preferred Skills (Optional / Plus)", "30% Weight", prefMatched, prefMissing, false);

    return coreHtml + prefHtml;
}

function renderTop10JobsBatch() {
    const listEl = document.getElementById("top10-jobs-list");
    const startIndex = (top10CurrentPage - 1) * TOP10_PAGE_SIZE;
    const endIndex = startIndex + TOP10_PAGE_SIZE;
    const jobsBatch = allTop10Jobs.slice(startIndex, endIndex);

    // Track the subset that is currently rendered so the select functionality works correctly
    if (top10CurrentPage === 1) {
        currentTop10Jobs = [...jobsBatch];
    } else {
        currentTop10Jobs = [...currentTop10Jobs, ...jobsBatch];
    }

    jobsBatch.forEach((job, batchIdx) => {
        const idx = startIndex + batchIdx;
            const hasMatchPct = typeof job.match_percentage === "number";
            const matchColor = !hasMatchPct ? "var(--primary-glow)" : (job.match_percentage >= 80 ? "var(--accent-emerald)" : (job.match_percentage >= 60 ? "var(--primary-glow)" : "var(--accent-amber)"));
            const matchBg = !hasMatchPct ? "rgba(56, 189, 248, 0.12)" : (job.match_percentage >= 80 ? "rgba(16, 185, 129, 0.12)" : (job.match_percentage >= 60 ? "rgba(56, 189, 248, 0.12)" : "rgba(245, 158, 11, 0.12)"));
            const matchBadgeLabel = hasMatchPct ? `${job.match_percentage}% Match` : "Direct Portal Match";
            
            const ghostScore = job.ghost_report ? job.ghost_report.ghost_score : 15;
            const ghostStatus = job.ghost_report ? job.ghost_report.status : "Active Hiring";
            const ghostColor = ghostScore >= 60 ? "var(--accent-rose)" : (ghostScore >= 35 ? "var(--accent-amber)" : "var(--accent-emerald)");

            const card = document.createElement("div");
            card.style.cssText = "background: var(--bg-pill); backdrop-filter: blur(16px); border: 1px solid var(--border-glass); border-top: 1px solid var(--border-glass-highlight); border-radius: 14px; padding: 1.2rem; display: flex; flex-direction: column; gap: 0.9rem; transition: var(--transition-smooth);";
            card.onmouseover = () => { card.style.borderColor = "var(--primary-glow)"; card.style.transform = "translateY(-2px)"; card.style.boxShadow = "0 8px 24px rgba(0,0,0,0.3)"; };
            card.onmouseout = () => { card.style.borderColor = "var(--border-glass)"; card.style.transform = "translateY(0)"; card.style.boxShadow = "none"; };

            // Render Core & Preferred Skills Badges
            const skillsHtml = buildSkillGroupsHtml(job.match_results, { compact: true, maxPerGroup: 4 });

            const safeCompany = escapeHtml(job.company || "");
            const safeRole = escapeHtml(job.role || "");
            const safeSource = escapeHtml(job.source || "Verified Gateway");
            const hasApplyLink = Boolean(job.url && job.apply_link_available !== false);
            const hasSourceJdUrl = Boolean(!hasApplyLink && job.url);
            const isWebFallbackJd = Boolean(!hasApplyLink && job.url && (job.jd_origin === "external_web_role_jd" || /web scraped jd/i.test(job.source || "")));
            const safeUrl = escapeHtml(job.url || "");
            const safeJd = escapeHtml(job.jd || "");

            const urlDisplayHtml = hasApplyLink
              ? `<!-- DIRECT JOB URL DISPLAY -->
              <div style="margin-bottom: 0.8rem; font-size: 0.75rem; background: rgba(56, 189, 248, 0.05); border: 1px solid rgba(56, 189, 248, 0.15); padding: 0.5rem 0.7rem; border-radius: 6px; word-break: break-all; display: flex; align-items: flex-start; gap: 0.5rem; border-left: 3px solid var(--primary-glow);">
                <i class="fa-solid fa-globe" style="color: var(--primary-glow); font-size: 0.85rem; flex-shrink: 0; margin-top: 0.15rem;"></i>
                <div style="display: flex; flex-direction: column; gap: 0.15rem;">
                  <span style="color: var(--text-secondary); font-size: 0.65rem; text-transform: uppercase; letter-spacing: 0.5px; font-weight: 600;">Direct Real Job URL</span>
                  <a href="${safeUrl}" target="_blank" rel="noopener noreferrer" style="color: var(--primary-glow); text-decoration: none; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; line-height: 1.3;" onmouseover="this.style.textDecoration='underline';" onmouseout="this.style.textDecoration='none';">
                    ${safeUrl}
                  </a>
                </div>
              </div>`
              : isWebFallbackJd
              ? `<div style="margin-bottom: 0.8rem; font-size: 0.75rem; background: rgba(245, 158, 11, 0.06); border: 1px solid rgba(245, 158, 11, 0.25); padding: 0.6rem 0.75rem; border-radius: 6px; word-break: break-all; display: flex; align-items: flex-start; gap: 0.5rem; border-left: 3px solid var(--accent-amber);">
                <i class="fa-solid fa-earth-americas" style="color: var(--accent-amber); font-size: 0.85rem; flex-shrink: 0; margin-top: 0.15rem;"></i>
                <div style="display: flex; flex-direction: column; gap: 0.2rem;">
                  <span style="color: var(--accent-amber); font-size: 0.66rem; text-transform: uppercase; letter-spacing: 0.5px; font-weight: 700;">Not on ${safeCompany} Career Page — Scraped Same-Role JD from Web</span>
                  <span style="color: var(--text-secondary); font-size: 0.73rem;">Matched your resume against a public JD for this role scraped from an external website (no direct apply link to ${safeCompany}):</span>
                  <a href="${safeUrl}" target="_blank" rel="noopener noreferrer" style="color: var(--primary-glow); text-decoration: none; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; line-height: 1.3;" onmouseover="this.style.textDecoration='underline';" onmouseout="this.style.textDecoration='none';">
                    ${safeUrl}
                  </a>
                </div>
              </div>`
              : hasSourceJdUrl
              ? `<div style="margin-bottom: 0.8rem; font-size: 0.75rem; background: rgba(245, 158, 11, 0.06); border: 1px solid rgba(245, 158, 11, 0.22); padding: 0.55rem 0.75rem; border-radius: 6px; word-break: break-all; display: flex; align-items: flex-start; gap: 0.5rem; border-left: 3px solid var(--accent-amber);">
                <i class="fa-solid fa-file-lines" style="color: var(--accent-amber); font-size: 0.85rem; flex-shrink: 0; margin-top: 0.15rem;"></i>
                <div style="display: flex; flex-direction: column; gap: 0.15rem;">
                  <span style="color: var(--accent-amber); font-size: 0.65rem; text-transform: uppercase; letter-spacing: 0.5px; font-weight: 700;">Scraped Public JD Source (No Direct Apply Link)</span>
                  <a href="${safeUrl}" target="_blank" rel="noopener noreferrer" style="color: var(--primary-glow); text-decoration: none; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; line-height: 1.3;" onmouseover="this.style.textDecoration='underline';" onmouseout="this.style.textDecoration='none';">
                    ${safeUrl}
                  </a>
                </div>
              </div>`
              : `<div style="margin-bottom: 0.8rem; font-size: 0.75rem; background: rgba(245, 158, 11, 0.06); border: 1px solid rgba(245, 158, 11, 0.22); padding: 0.55rem 0.75rem; border-radius: 6px; display: flex; align-items: center; gap: 0.5rem; border-left: 3px solid var(--accent-amber); color: var(--text-secondary);">
                <i class="fa-solid fa-shield-halved" style="color: var(--accent-amber); font-size: 0.85rem; flex-shrink: 0;"></i>
                <span>Portal restricts automated scraping — showing Reference JD &amp; Resume Match (no direct apply link available).</span>
              </div>`;

            const openLinkBtnHtml = hasApplyLink
              ? `<a href="${safeUrl}" target="_blank" rel="noopener noreferrer" class="custom-button secondary" style="padding: 0.42rem 0.9rem; font-size: 0.78rem; text-decoration: none; color: var(--primary-glow); border-color: rgba(56, 189, 248, 0.4); display: inline-flex; align-items: center; gap: 0.45rem; border-radius: 8px; background: rgba(56, 189, 248, 0.06);" title="Visit authentic company posting in new tab">
                  <i class="fa-solid fa-arrow-up-right-from-square"></i> Open Company Job Link
                </a>`
              : `<span style="font-size: 0.76rem; color: var(--text-muted); font-style: italic;">Direct apply link unavailable</span>`;

            const copyBtnHtml = hasApplyLink
              ? `<button type="button" id="btn-copy-top10-${idx}" class="custom-button secondary" style="padding: 0.42rem 0.7rem; font-size: 0.78rem; border-radius: 8px;" title="Copy Job URL to Clipboard">
                    <i class="fa-regular fa-copy"></i>
                  </button>`
              : "";

            card.innerHTML = `
              <!-- CARD HEADER: COMPANY, ROLE, MATCH SCORE -->
              <div style="display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem;">
                <div>
                  <div style="display: flex; align-items: center; gap: 0.6rem; flex-wrap: wrap; margin-bottom: 0.25rem;">
                    <span style="font-weight: 800; color: var(--text-primary); font-size: 1.05rem; font-family: var(--font-heading); display: inline-flex; align-items: center; gap: 0.4rem;">
                      <i class="fa-solid fa-building" style="color: var(--primary-glow); font-size: 0.9rem;"></i> ${safeCompany}
                    </span>
                    <span class="match-tag" style="background: rgba(56, 189, 248, 0.1); color: var(--primary-glow); border-color: rgba(56, 189, 248, 0.25); font-size: 0.72rem; padding: 0.15rem 0.55rem;">
                      ${safeSource}
                    </span>
                  </div>
                  <h4 style="font-size: 0.95rem; color: var(--text-primary); font-weight: 600; margin: 0;">${safeRole}</h4>
                </div>
                
                <div style="display: flex; flex-direction: column; align-items: flex-end; gap: 0.35rem; flex-shrink: 0;">
                  <span style="background: ${matchBg}; border: 1px solid ${matchColor}; color: ${matchColor}; font-weight: 800; font-size: 0.85rem; padding: 0.3rem 0.8rem; border-radius: 20px; box-shadow: 0 0 12px ${matchColor}33;">
                    ${matchBadgeLabel}
                  </span>
                  <button type="button" id="btn-ghost-top10-${idx}" style="font-size: 0.72rem; color: ${ghostColor}; background: rgba(255,255,255,0.03); border: 1px solid ${ghostColor}44; border-radius: 999px; padding: 0.16rem 0.55rem; display: inline-flex; align-items: center; gap: 0.35rem; cursor: pointer; font-weight: 600;" title="Click to view detailed Ghost-Job Risk parameters">
                    <i class="fa-solid fa-ghost"></i> ${ghostScore}% Ghost Risk <i class="fa-solid fa-circle-info" style="font-size:0.68rem; opacity:0.85;"></i>
                  </button>
                </div>
              </div>

              <!-- SKILLS BREAKDOWN -->
              ${skillsHtml}

              <!-- WEBSITE JD PREVIEW + EXPAND TOGGLE -->
              <div style="background: rgba(0,0,0,0.2); padding: 0.7rem 0.85rem; border-radius: 8px; border: 1px solid var(--border-glass); margin-bottom: 0.5rem;">
                <div id="top10-jd-body-${idx}" style="font-size: 0.82rem; color: var(--text-secondary); line-height: 1.55; white-space: pre-line; max-height: 4.8em; overflow: hidden;">${safeJd}</div>
                <button type="button" id="btn-toggle-jd-${idx}" style="margin-top: 0.45rem; background: none; border: none; color: var(--primary-glow); font-size: 0.76rem; font-weight: 600; cursor: pointer; padding: 0;">
                  <i class="fa-solid fa-chevron-down"></i> Show Full Website JD
                </button>
              </div>

              ${urlDisplayHtml}

              <!-- ACTION FOOTER: DIRECT JOB LINK, LOAD JD & SELECT & RUN -->
              <div style="display: flex; justify-content: space-between; align-items: center; gap: 0.8rem; border-top: 1px solid var(--border-glass); padding-top: 0.7rem; flex-wrap: wrap;">
                ${openLinkBtnHtml}
                
                <div style="display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap;">
                  ${copyBtnHtml}
                  <button type="button" id="btn-load-jd-${idx}" class="custom-button secondary" style="padding: 0.42rem 0.85rem; font-size: 0.78rem; border-radius: 8px; border-color: rgba(16, 185, 129, 0.4); color: var(--accent-emerald); background: rgba(16, 185, 129, 0.08);" title="Load this role link and JD into the form">
                    <i class="fa-solid fa-file-import"></i> Load JD
                  </button>
                  <button type="button" id="btn-traj-top10-${idx}" class="custom-button secondary" style="padding: 0.42rem 0.85rem; font-size: 0.78rem; border-radius: 8px; border-color: rgba(56, 189, 248, 0.4); color: var(--primary-glow); background: rgba(56, 189, 248, 0.06);" title="View Career Trajectory">
                    <i class="fa-solid fa-code-branch"></i>
                  </button>
                  <button type="button" onclick="selectTop10Job(${idx})" class="custom-button" style="padding: 0.42rem 1.1rem; font-size: 0.78rem; border-radius: 8px;">
                    <i class="fa-solid fa-bolt"></i> Select & Run Pipeline
                  </button>
                </div>
              </div>
            `;
            listEl.appendChild(card);

            document.getElementById(`btn-toggle-jd-${idx}`).onclick = () => {
                const jdBody = document.getElementById(`top10-jd-body-${idx}`);
                const tBtn = document.getElementById(`btn-toggle-jd-${idx}`);
                const isExpanded = jdBody.style.maxHeight === "none";
                if (isExpanded) {
                    jdBody.style.maxHeight = "4.8em";
                    jdBody.style.overflow = "hidden";
                    tBtn.innerHTML = `<i class="fa-solid fa-chevron-down"></i> Show Full Website JD`;
                } else {
                    jdBody.style.maxHeight = "none";
                    jdBody.style.overflow = "visible";
                    tBtn.innerHTML = `<i class="fa-solid fa-chevron-up"></i> Collapse JD`;
                }
            };

            const copyBtn = document.getElementById(`btn-copy-top10-${idx}`);
            if (copyBtn) {
                copyBtn.onclick = () => {
                    navigator.clipboard.writeText(job.url || "");
                };
            }

            document.getElementById(`btn-load-jd-${idx}`).onclick = () => {
                loadTop10JobIntoForm(idx);
            };
            
            const ghostBtn = document.getElementById(`btn-ghost-top10-${idx}`);
            if (ghostBtn && job.ghost_report) {
                ghostBtn.onclick = () => {
                    openGhostRiskModal(job.ghost_report, job.company, job.role);
                };
            }

            document.getElementById(`btn-traj-top10-${idx}`).onclick = () => {
                renderDynamicTrajectoryGraph(job);
                switchTab("tab-graph", document.querySelector('[onclick*="tab-graph"]'));
            };
        });

        const loadMoreBtn = document.getElementById("top10-load-more");
        if (allTop10Jobs.length > endIndex) {
            loadMoreBtn.style.display = "block";
        } else {
            loadMoreBtn.style.display = "none";
        }
}

function loadMoreTop10() {
    top10CurrentPage++;
    renderTop10JobsBatch();
}

function loadTop10JobIntoForm(index) {
    const job = currentTop10Jobs[index];
    if (!job) return null;

    const hasApplyLink = Boolean(job.url && job.apply_link_available !== false);
    document.getElementById("jd-url").value = job.url || "";
    document.getElementById("jd-company").value = job.company;
    document.getElementById("jd-role").value = job.role;
    document.getElementById("jd-text").value = job.jd;
    currentJdText = job.jd;

    renderScrapeStatusBanner({
        available: true,
        company: job.company,
        role: job.role,
        url: job.url || "",
        referenceOnly: !hasApplyLink,
        jdOrigin: job.jd_origin || "",
        jdSource: job.source || ""
    });

    const ghostCard = document.getElementById("result-ghost-card");
    const ghostScoreEl = document.getElementById("result-ghost-score");
    const ghostIndicatorEl = document.getElementById("result-ghost-indicator");

    if (job.ghost_report) {
        renderPipelineGhostCard(job.ghost_report, job.company, job.role);
    } else if (ghostCard) {
        ghostCard.style.display = "none";
    }
    return job;
}

function selectTop10Job(index) {
    const job = loadTop10JobIntoForm(index);
    if (!job) return;

    // Trigger pipeline automatically!
    triggerMatchingPipeline();
}

// 4. SEQUENTIAL PIPELINE TRIGGER
async function triggerMatchingPipeline() {
    const resumeText = document.getElementById("resume-text").value;
    const jdText = document.getElementById("jd-text").value;
    const company = document.getElementById("jd-company").value;
    const role = document.getElementById("jd-role").value;

    if (!resumeText || !jdText || !company || !role) {
        alert("Please ensure Resume, Job Description, Company and Role fields are fully filled.");
        return;
    }

    loadingOverlay.style.display = "flex";

    try {
        // Run full RAG pipeline
        const pipelineRes = await fetch("/api/run-pipeline", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                resume_text: resumeText,
                jd_text: jdText,
                company: company,
                role: role
            })
        });
        
        const pipelineData = await pipelineRes.json();
        
        // Fetch detailed match results
        const jdUrl = (document.getElementById("jd-url") ? document.getElementById("jd-url").value : "") || "";
        const matchRes = await fetch("/api/match-job", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                resume_text: resumeText,
                jd_text: jdText,
                company: company,
                role: role,
                url: jdUrl
            })
        });
        const matchData = await matchRes.json();
        
        populatePipelineResults(pipelineData, matchData, company, role);
    } catch (e) {
        alert("Pipeline failed: " + e.message);
    } finally {
        loadingOverlay.style.display = "none";
    }
}

function renderSkillAlignmentMapping(match) {
    const box = document.getElementById("result-skill-alignments-box");
    if (!box) return;

    const resumeSkills = (match && match.resume_skills_extracted) || [];
    const jdSkills = (match && match.jd_skills_extracted) || [
        ...((match && match.core_skills_matched) || []),
        ...((match && match.core_skills_missing) || []),
        ...((match && match.preferred_skills_matched) || []),
        ...((match && match.preferred_skills_missing) || [])
    ];
    const alignments = (match && match.skill_alignments) || [];
    if (resumeSkills.length === 0 && jdSkills.length === 0 && alignments.length === 0) {
        box.style.display = "none";
        box.innerHTML = "";
        return;
    }

    const matchedResLow = new Set(alignments.map(a => String(a.resume_skill || "").toLowerCase()));
    const matchedJdLow = new Set(alignments.map(a => String(a.jd_skill || "").toLowerCase()));
    const matchedJdByResLow = {};
    const matchedResByJdLow = {};
    alignments.forEach(a => {
        const kr = String(a.resume_skill || "").toLowerCase();
        if (!matchedJdByResLow[kr]) matchedJdByResLow[kr] = [];
        matchedJdByResLow[kr].push(a.jd_skill);
        const kj = String(a.jd_skill || "").toLowerCase();
        if (!matchedResByJdLow[kj]) matchedResByJdLow[kj] = [];
        matchedResByJdLow[kj].push(a.resume_skill);
    });

    const resumeBadgesHtml = resumeSkills.map(rs => {
        const isHit = matchedResLow.has(rs.toLowerCase());
        const tip = isHit ? ` title="Matches JD skill: ${escapeHtml((matchedJdByResLow[rs.toLowerCase()] || []).join(', '))}"` : "";
        return isHit
            ? `<span${tip} style="display:inline-flex; align-items:center; gap:0.3rem; font-size:0.75rem; font-weight:700; padding:0.24rem 0.62rem; border-radius:999px; background:rgba(16,185,129,0.18); color:#6ee7b7; border:1px solid var(--accent-emerald); box-shadow:0 0 10px rgba(16,185,129,0.18);"><i class="fa-solid fa-check" style="font-size:0.68rem;"></i> ${escapeHtml(rs)}</span>`
            : `<span style="display:inline-flex; align-items:center; font-size:0.74rem; padding:0.22rem 0.58rem; border-radius:999px; background:rgba(255,255,255,0.04); color:var(--text-muted); border:1px solid rgba(255,255,255,0.08);">${escapeHtml(rs)}</span>`;
    }).join("");

    const jdUniqueSkills = [...new Set(jdSkills)];
    const jdMatchedCount = jdUniqueSkills.filter(js => matchedJdLow.has(js.toLowerCase())).length;
    const jdBadgesHtml = jdUniqueSkills.map(js => {
        const isHit = matchedJdLow.has(js.toLowerCase());
        const tip = isHit ? ` title="Matched by Resume skill: ${escapeHtml((matchedResByJdLow[js.toLowerCase()] || []).join(', '))}"` : ` title="Not matched yet in resume"`;
        return isHit
            ? `<span${tip} style="display:inline-flex; align-items:center; gap:0.3rem; font-size:0.75rem; font-weight:700; padding:0.24rem 0.62rem; border-radius:999px; background:rgba(56,189,248,0.18); color:#7dd3fc; border:1px solid var(--primary-glow); box-shadow:0 0 10px rgba(56,189,248,0.18);"><i class="fa-solid fa-check" style="font-size:0.68rem;"></i> ${escapeHtml(js)}</span>`
            : `<span${tip} style="display:inline-flex; align-items:center; font-size:0.74rem; padding:0.22rem 0.58rem; border-radius:999px; background:rgba(255,255,255,0.04); color:var(--text-muted); border:1px solid rgba(255,255,255,0.08);">${escapeHtml(js)}</span>`;
    }).join("");

    const alignmentRowsHtml = alignments.map(a => {
        const isCore = a.category === "Core";
        const catColor = isCore ? "var(--accent-emerald)" : "var(--primary-glow)";
        const catBg = isCore ? "rgba(16,185,129,0.12)" : "rgba(56,189,248,0.12)";
        const typeLabel = a.match_type === "Semantic" && a.confidence
            ? `Semantic ${Math.round(a.confidence * 100)}%`
            : (a.match_type || "Exact");
        const evidenceHtml = a.resume_evidence
            ? `<div style="font-size:0.72rem; color:var(--text-muted); margin-top:0.22rem; line-height:1.35;">Resume evidence: "${escapeHtml(a.resume_evidence)}"</div>`
            : "";
        return `
          <div style="background:rgba(255,255,255,0.025); border:1px solid rgba(255,255,255,0.08); border-left:3px solid ${catColor}; border-radius:8px; padding:0.55rem 0.75rem;">
            <div style="display:flex; align-items:center; justify-content:space-between; gap:0.6rem; flex-wrap:wrap;">
              <div style="display:flex; align-items:center; gap:0.45rem; flex-wrap:wrap; font-size:0.8rem;">
                <span style="font-weight:700; color:#6ee7b7; background:rgba(16,185,129,0.14); padding:0.12rem 0.48rem; border-radius:6px; border:1px solid rgba(16,185,129,0.35);">Resume: ${escapeHtml(a.resume_skill)}</span>
                <i class="fa-solid fa-arrow-right" style="color:var(--primary-glow); font-size:0.75rem;"></i>
                <span style="font-weight:700; color:var(--text-primary); background:rgba(56,189,248,0.12); padding:0.12rem 0.48rem; border-radius:6px; border:1px solid rgba(56,189,248,0.3);">JD: ${escapeHtml(a.jd_skill)}</span>
              </div>
              <div style="display:flex; align-items:center; gap:0.35rem;">
                <span style="font-size:0.68rem; font-weight:700; color:${catColor}; background:${catBg}; padding:0.1rem 0.45rem; border-radius:999px;">${escapeHtml(a.category)}</span>
                <span style="font-size:0.68rem; color:var(--text-secondary); background:rgba(255,255,255,0.05); padding:0.1rem 0.45rem; border-radius:999px;">${escapeHtml(typeLabel)}</span>
              </div>
            </div>
            ${evidenceHtml}
          </div>
        `;
    }).join("");

    box.style.display = "block";
    box.innerHTML = `
      <div style="display:flex; flex-direction:column; gap:0.95rem;">
        <div>
          <div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem; margin-bottom:0.5rem; flex-wrap:wrap;">
            <span style="font-size:0.84rem; font-weight:700; color:var(--text-primary);"><i class="fa-solid fa-file-circle-check" style="color:var(--accent-emerald); margin-right:0.35rem;"></i> Step 1: Skills Fetched from Resume (Matching Highlighted)</span>
            <span style="font-size:0.72rem; color:var(--accent-emerald); font-weight:600;">${matchedResLow.size} matched / ${resumeSkills.length} extracted</span>
          </div>
          <div style="display:flex; flex-wrap:wrap; gap:0.4rem;">${resumeBadgesHtml || '<span style="font-size:0.78rem; color:var(--text-muted);">No standalone resume skill tokens extracted; semantic matching used.</span>'}</div>
        </div>
        <div style="border-top:1px solid rgba(255,255,255,0.08); padding-top:0.85rem;">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem; margin-bottom:0.5rem; flex-wrap:wrap;">
            <span style="font-size:0.84rem; font-weight:700; color:var(--text-primary);"><i class="fa-solid fa-briefcase" style="color:var(--primary-glow); margin-right:0.35rem;"></i> Skills Extracted from Job Description (Matching Highlighted)</span>
            <div style="display:flex; align-items:center; gap:0.55rem;">
              <span style="font-size:0.72rem; color:var(--primary-glow); font-weight:600;">${jdMatchedCount} matched / ${jdUniqueSkills.length} extracted</span>
              <button type="button" id="btn-toggle-jd-extracted" style="background:rgba(56,189,248,0.1); border:1px solid rgba(56,189,248,0.3); color:var(--primary-glow); font-size:0.7rem; font-weight:600; padding:0.15rem 0.55rem; border-radius:999px; cursor:pointer;">Hide</button>
            </div>
          </div>
          <div id="jd-extracted-skills-pills" style="display:flex; flex-wrap:wrap; gap:0.4rem;">${jdBadgesHtml || '<span style="font-size:0.78rem; color:var(--text-muted);">No standalone JD skill tokens extracted.</span>'}</div>
        </div>
        <div style="border-top:1px solid rgba(255,255,255,0.08); padding-top:0.85rem;">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem; margin-bottom:0.55rem; flex-wrap:wrap;">
            <span style="font-size:0.84rem; font-weight:700; color:var(--text-primary);"><i class="fa-solid fa-link" style="color:var(--primary-glow); margin-right:0.35rem;"></i> Step 2: Resume Skill → JD Skill Matches</span>
            <span style="font-size:0.72rem; color:var(--text-secondary);">${alignments.length} aligned JD requirement${alignments.length === 1 ? '' : 's'}</span>
          </div>
          <div style="display:flex; flex-direction:column; gap:0.45rem; max-height:260px; overflow-y:auto;">${alignmentRowsHtml || '<span style="font-size:0.78rem; color:var(--text-muted);">No direct skill matches detected for this JD.</span>'}</div>
        </div>
      </div>
    `;

    const toggleJdBtn = document.getElementById("btn-toggle-jd-extracted");
    const jdPillsEl = document.getElementById("jd-extracted-skills-pills");
    if (toggleJdBtn && jdPillsEl) {
        toggleJdBtn.onclick = () => {
            const isHidden = jdPillsEl.style.display === "none";
            jdPillsEl.style.display = isHidden ? "flex" : "none";
            toggleJdBtn.innerText = isHidden ? "Hide" : "Show";
        };
    }
}

function renderHighlightedJdPreview(jdText, skillAlignments) {
    const wrapper = document.getElementById("jd-highlighted-wrapper");
    const bodyEl = document.getElementById("jd-highlighted-body");
    const countEl = document.getElementById("jd-highlight-count");
    if (!wrapper || !bodyEl) return;

    const rawText = String(jdText || "");
    const alignments = skillAlignments || [];
    if (!rawText.trim() || alignments.length === 0) {
        wrapper.style.display = "none";
        bodyEl.innerHTML = "";
        return;
    }

    // Collect non-overlapping keyword match spans on raw JD text before HTML escaping
    const termEntries = [];
    alignments.forEach(a => {
        const terms = (a.jd_terms && a.jd_terms.length > 0) ? a.jd_terms : [a.jd_skill];
        terms.forEach(t => {
            const cleanT = String(t || "").trim();
            if (cleanT.length >= 2) {
                termEntries.push({ term: cleanT, align: a });
            }
        });
    });
    termEntries.sort((a, b) => b.term.length - a.term.length);

    const spans = [];
    termEntries.forEach(({ term, align }) => {
        const escPat = term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
        const re = (term.includes("+") || term.includes("#") || term.includes("/"))
            ? new RegExp(escPat, "gi")
            : new RegExp(`\\b${escPat}\\b`, "gi");
        let m;
        while ((m = re.exec(rawText)) !== null) {
            const start = m.index;
            const end = start + m[0].length;
            if (!spans.some(s => start < s.end && end > s.start)) {
                spans.push({ start, end, align });
            }
        }
    });
    spans.sort((a, b) => a.start - b.start);

    let htmlOut = "";
    let cursor = 0;
    spans.forEach(s => {
        if (s.start > cursor) {
            htmlOut += escapeHtml(rawText.slice(cursor, s.start));
        }
        const matchedText = rawText.slice(s.start, s.end);
        const typeStr = s.align.match_type === "Semantic" && s.align.confidence
            ? `Semantic ${Math.round(s.align.confidence * 100)}%`
            : (s.align.match_type || "Exact");
        const tip = `Matched from Resume: ${s.align.resume_skill} (${s.align.category} • ${typeStr})`;
        htmlOut += `<mark title="${escapeHtml(tip)}" style="background:rgba(16,185,129,0.26); color:#6ee7b7; border-bottom:1.5px solid var(--accent-emerald); padding:0.04rem 0.24rem; border-radius:4px; font-weight:700;">${escapeHtml(matchedText)}</mark>`;
        cursor = s.end;
    });
    if (cursor < rawText.length) {
        htmlOut += escapeHtml(rawText.slice(cursor));
    }

    bodyEl.innerHTML = htmlOut;
    if (countEl) {
        countEl.innerText = `${spans.length} matching skill occurrence${spans.length === 1 ? '' : 's'} highlighted`;
    }
    wrapper.style.display = "block";
}

function populatePipelineResults(pipeline, match, company, role) {
    document.getElementById("results-placeholder").style.display = "none";
    const content = document.getElementById("results-content");
    content.style.display = "flex";

    // Set Scores
    const percent = Math.round(match.final_score * 100);
    const circle = document.getElementById("result-score-circle");
    circle.innerText = `${percent}%`;
    circle.style.background = `radial-gradient(circle, var(--bg-main) 62%, transparent 100%), conic-gradient(var(--primary-glow) 0deg, var(--accent-purple) ${percent * 3.6}deg, rgba(255,255,255,0.06) ${percent * 3.6}deg 360deg)`;

    document.getElementById("result-company-role").innerText = `${company} - ${role}`;
    document.getElementById("result-alignment-verdict").innerText = `Recos Similarity: ${match.recos_similarity} | G-Eval: ${match.geval_report.geval_index}/5.0 (${match.geval_report.verdict})`;

    // Populate Bias Table
    document.getElementById("result-bias-raw").innerText = `${pipeline.bias_report.raw_score}%`;
    document.getElementById("result-bias-anon").innerText = `${pipeline.bias_report.anonymized_score}%`;
    document.getElementById("result-bias-delta").innerText = `${pipeline.bias_report.fairness_delta}%`;
    document.getElementById("result-bias-status").innerText = pipeline.bias_report.status;

    // Populate / refresh Ghost-Job Risk card with full parameter breakdown modal support
    if (!currentPipelineGhostReport || currentPipelineGhostMeta.company !== company || currentPipelineGhostMeta.role !== role) {
        if (match && match.ghost_report) {
            renderPipelineGhostCard(match.ghost_report, company, role);
        }
    }

    // Populate Resume Skill Extraction -> JD Skill Alignment Map & Highlighted JD
    renderSkillAlignmentMapping(match);
    renderHighlightedJdPreview(document.getElementById("jd-text").value || "", match.skill_alignments || []);

    // Populate Skills (Core vs Preferred sections)
    const container = document.getElementById("result-skills-container");
    container.innerHTML = buildSkillGroupsHtml(match, { compact: false });

    // Populate Core Strict Filters & Preferred Ranking Signals
    const criteriaCard = document.getElementById("result-criteria-card");
    if (criteriaCard && match.core_filter_report && match.preferred_ranking_report) {
        const cf = match.core_filter_report;
        const pr = match.preferred_ranking_report;
        const badgeIcon = (ok) => ok
            ? `<i class="fa-solid fa-circle-check" style="color:var(--accent-emerald);"></i>`
            : `<i class="fa-solid fa-circle-xmark" style="color:var(--accent-rose);"></i>`;
        const yrsText = cf.years_of_experience.required_years > 0
            ? `${cf.years_of_experience.candidate_years}y / ${cf.years_of_experience.required_years}y req`
            : `${cf.years_of_experience.candidate_years}y detected (No min specified)`;
        const promPct = Math.round((pr.keyword_prominence_score || 0) * 100);
        const industriesStr = pr.industry_domain_overlap && pr.industry_domain_overlap.length > 0
            ? pr.industry_domain_overlap.join(", ")
            : "General / Cross-domain";
        const activityStr = pr.profile_activity_signals && pr.profile_activity_signals.length > 0
            ? pr.profile_activity_signals.join(", ")
            : "No external profile links detected";

        criteriaCard.style.display = "grid";
        criteriaCard.innerHTML = `
          <div class="skill-group">
            <div class="skill-group-header">
              <span>Core Must-Have Filters</span>
              <span style="color:${cf.passed_all_strict_filters ? 'var(--accent-emerald)' : 'var(--accent-rose)'};">
                ${cf.passed_all_strict_filters ? 'Passed' : 'Review Needed'}
              </span>
            </div>
            <div style="display:flex; flex-direction:column; gap:0.45rem; font-size:0.8rem; color:var(--text-secondary);">
              <div>${badgeIcon(cf.job_title_alignment.passed)} <strong>Job Title:</strong> ${escapeHtml(cf.job_title_alignment.candidate_role)} vs ${escapeHtml(cf.job_title_alignment.target_role)}</div>
              ${cf.seniority_alignment ? `<div>${badgeIcon(cf.seniority_alignment.passed)} <strong>Career Level:</strong> ${escapeHtml(cf.seniority_alignment.detail)}</div>` : ""}
              <div>${badgeIcon(cf.years_of_experience.passed)} <strong>Experience:</strong> ${escapeHtml(yrsText)}</div>
              <div>${badgeIcon(cf.education_credentials.passed)} <strong>Education:</strong> ${escapeHtml(cf.education_credentials.detail)}</div>
              <div>${badgeIcon(cf.location_authorization.passed)} <strong>Location/Auth:</strong> ${escapeHtml(cf.location_authorization.detail)}</div>
            </div>
          </div>
          <div class="skill-group">
            <div class="skill-group-header">
              <span>Preferred Ranking Signals</span>
              <span style="color:var(--primary-glow);">Prominence: ${promPct}%</span>
            </div>
            <div style="display:flex; flex-direction:column; gap:0.45rem; font-size:0.8rem; color:var(--text-secondary);">
              <div><i class="fa-solid fa-layer-group" style="color:var(--primary-glow);"></i> <strong>Industry/Domain:</strong> ${escapeHtml(industriesStr)}</div>
              <div><i class="fa-solid fa-chart-line" style="color:var(--accent-emerald);"></i> <strong>Outcome-Backed Skills:</strong> ${pr.outcome_backed_skills_count} top-half/metric hits</div>
              <div><i class="fa-solid fa-bolt" style="color:var(--accent-purple);"></i> <strong>Profile Signals:</strong> ${escapeHtml(activityStr)}</div>
            </div>
          </div>
        `;
    } else if (criteriaCard) {
        criteriaCard.style.display = "none";
    }

    // Populate Counterfactual explanations
    const resGrid = document.getElementById("result-resources");
    resGrid.innerHTML = "";
    
    if (match.counterfactuals.length === 0) {
        resGrid.innerHTML = `<div style="font-size:0.85rem; color:var(--text-secondary);">No missing skills. Resume is perfectly tailored!</div>`;
    } else {
        match.counterfactuals.forEach(c => {
            const resources = Array.isArray(c.resources) && c.resources.length > 0
                ? c.resources
                : (c.learning_resource_url ? [{ kind: "reference", title: c.learning_resource_title || "Study Resource", url: c.learning_resource_url, source: "Recommended", meta: "" }] : []);
            const resLinksHtml = resources.map(r => {
                const isVid = r.kind === "video";
                const icon = isVid ? "fa-brands fa-youtube" : "fa-solid fa-book-open";
                const accent = isVid ? "#f87171" : "var(--primary-glow)";
                const bg = isVid ? "rgba(248,113,113,0.10)" : "rgba(56,189,248,0.10)";
                const border = isVid ? "rgba(248,113,113,0.32)" : "rgba(56,189,248,0.32)";
                const metaBadge = r.meta ? `<span style="color:var(--text-muted); font-size:0.71rem;"> (${escapeHtml(r.meta)})</span>` : "";
                return `
                  <a href="${escapeHtml(r.url)}" target="_blank" rel="noopener noreferrer" style="display:flex; align-items:center; justify-content:space-between; gap:0.6rem; text-decoration:none; background:${bg}; border:1px solid ${border}; border-radius:8px; padding:0.42rem 0.7rem; margin-top:0.35rem;">
                    <span style="display:flex; align-items:center; gap:0.45rem; font-size:0.76rem; color:var(--text-primary); line-height:1.35;">
                      <i class="${icon}" style="color:${accent}; flex-shrink:0;"></i>
                      <span><strong>${escapeHtml(r.source || (isVid ? "Top Video" : "Reference"))}:</strong> ${escapeHtml(r.title)}${metaBadge}</span>
                    </span>
                    <i class="fa-solid fa-up-right-from-square" style="color:${accent}; font-size:0.72rem; flex-shrink:0;"></i>
                  </a>
                `;
            }).join("");

            resGrid.innerHTML += `
              <div class="resource-item" style="flex-direction:column; align-items:stretch; gap:0.35rem;">
                <div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem; flex-wrap:wrap;">
                  <div style="font-size:0.9rem; font-weight:700; color:var(--text-primary);">Missing: ${escapeHtml(c.skill)} <span style="color:var(--accent-rose); font-size:0.75rem; font-weight:600; background:rgba(244,63,94,0.1); padding:0.1rem 0.5rem; border-radius:6px; margin-left:0.4rem;">Impact: ${escapeHtml(c.impact_score)}</span></div>
                </div>
                <div style="font-size:0.8rem; color:var(--text-secondary); line-height:1.45;">${escapeHtml(c.recommendation)}</div>
                <div style="display:flex; flex-direction:column;">${resLinksHtml}</div>
              </div>
            `;
        });
    }

    // Cover letter block
    document.getElementById("result-cover-letter").value = pipeline.cover_letter;
    document.getElementById("result-aflow-name").innerText = pipeline.optimal_template_used;
    document.getElementById("result-dna-name").innerText = pipeline.culture_dna;

    // Tailored resume block
    if (document.getElementById("result-tailored-resume")) {
        document.getElementById("result-tailored-resume").value = pipeline.tailored_resume || "Generating tailored resume...";
    }

    // Attach scheduling / instantly apply buttons
    const schedBtn = document.getElementById("btn-schedule-app");
    schedBtn.onclick = () => runScheduling(pipeline.application_id);
    
    const applyBtn = document.getElementById("btn-apply-app");
    applyBtn.onclick = () => runInstantApplication(pipeline.application_id);

    // Dynamic focus scroll
    content.scrollIntoView({ behavior: "smooth" });
}

// 5. RUN CHRONO SCHEDULER
async function runScheduling(appId) {
    try {
        const res = await fetch("/api/schedule-job", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ application_id: appId, timezone: "US/Eastern" })
        });
        const data = await res.json();
        
        alert(`Successfully queued application ID ${appId} for ${data.scheduled_time} (optimal midweek index).`);
        refreshDashboardData();
        
        // Switch to timeline queue tab
        switchTab("tab-scheduler", document.querySelector('[onclick*="tab-scheduler"]'));
    } catch (e) {
        alert("Scheduling failed: " + e.message);
    }
}

// 6. RUN AUTO APPLIER FORM FILLER
async function runInstantApplication(appId) {
    loadingOverlay.querySelector("h3").innerText = "Executing Playwright Form Automation...";
    loadingOverlay.style.display = "flex";

    try {
        const res = await fetch(`/api/apply-now/${appId}`, { method: "POST" });
        const data = await res.json();
        
        alert(`Application submission completed!\n\nLogs:\n${data.logs.slice(-3).join('\n')}`);
        refreshDashboardData();
        switchTab("tab-kanban", document.querySelector('[onclick*="tab-kanban"]'));
    } catch (e) {
        alert("Browser submission automation error: " + e.message);
    } finally {
        loadingOverlay.querySelector("h3").innerText = "Executing Sequential Agent Pipeline...";
        loadingOverlay.style.display = "none";
    }
}

// 7. POPULATE KANBAN PANEL
function populateKanbanBoard() {
    const cols = {
        "matched": document.getElementById("cards-matched"),
        "scheduled": document.getElementById("cards-scheduled"),
        "applied": document.getElementById("cards-applied"),
        "got reply": document.getElementById("cards-replied")
    };

    // Clean columns
    for (let c in cols) {
        if (cols[c]) cols[c].innerHTML = "";
    }

    let counts = { "matched": 0, "scheduled": 0, "applied": 0, "got reply": 0 };

    applicationsList.forEach(app => {
        let colKey = app.status;
        if (colKey === "parsed") colKey = "matched"; // unify
        if (colKey === "ghosted") colKey = "applied"; // render in applied column or ghosted list
        
        const listEl = cols[colKey];
        if (listEl) {
            counts[colKey]++;
            const pct = Math.round(app.match_score * 100);
            
            const card = document.createElement("div");
            card.className = "issue-card";
            card.draggable = true;
            card.id = `app-card-${app.id}`;
            card.ondragstart = (e) => dragStart(e, app.id);
            
            card.innerHTML = `
              <div class="issue-company">${app.company}</div>
              <div class="issue-role">${app.role}</div>
              <div class="issue-meta">
                <span class="match-tag" style="background:${app.match_score >= 0.8 ? 'rgba(16,185,129,0.15)' : 'rgba(139,92,246,0.15)'}; color:${app.match_score >= 0.8 ? 'var(--accent-emerald)' : 'var(--accent-purple)'}">${pct}% match</span>
                <span>Tone: ${app.culture_tone || 'Direct'}</span>
              </div>
              <div style="display:flex; justify-content:flex-end; gap:0.6rem; margin-top:1rem; padding-top:0.8rem; border-top:1px solid var(--border-glass); flex-wrap:wrap;">
                <button onclick="openTailoredResumeModal('${app.company}', '${app.role}', \`${(app.jd || '').replace(/`/g, "'").replace(/\$/g, "&#36;")}\`)" class="custom-button secondary" style="padding:0.35rem 0.75rem; font-size:0.75rem; border-color:rgba(16,185,129,0.3); color:var(--accent-emerald);"><i class="fa-solid fa-file-user"></i> Resume</button>
                ${app.status === 'matched' ? `<button onclick="runScheduling(${app.id})" class="custom-button secondary" style="padding:0.35rem 0.75rem; font-size:0.75rem; border-color:rgba(168,85,247,0.3); color:var(--text-primary);"><i class="fa-solid fa-calendar-check" style="color:var(--accent-purple);"></i> Schedule</button>` : ''}
                ${app.status === 'scheduled' ? `<button onclick="runInstantApplication(${app.id})" class="custom-button" style="padding:0.35rem 0.75rem; font-size:0.75rem;"><i class="fa-solid fa-paper-plane"></i> Apply Now</button>` : ''}
              </div>
            `;
            listEl.appendChild(card);
        }
    });

    // Update badges
    document.getElementById("badge-matched").innerText = counts["matched"];
    document.getElementById("badge-scheduled").innerText = counts["scheduled"];
    document.getElementById("badge-applied").innerText = counts["applied"];
    document.getElementById("badge-replied").innerText = counts["got reply"];
}

// 8. DRAG AND DROP HANDLERS
let activeDraggedId = null;

function dragStart(ev, appId) {
    activeDraggedId = appId;
    ev.dataTransfer.setData("text/plain", appId);
}

function allowDrop(ev) {
    ev.preventDefault();
    ev.currentTarget.classList.add("dragover");
}

function dragLeave(ev) {
    ev.currentTarget.classList.remove("dragover");
}

async function drop(ev, status) {
    ev.preventDefault();
    ev.currentTarget.classList.remove("dragover");
    
    const appId = ev.dataTransfer.getData("text/plain") || activeDraggedId;
    if (!appId) return;

    try {
        await fetch("/api/update-status", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ application_id: parseInt(appId), status: status })
        });
        
        refreshDashboardData();
    } catch (e) {
        console.error("Drop status update failed:", e);
    }
}

// 9. POPULATE SCHEDULER timeline
function populateSchedulerTable() {
    const tableBody = document.getElementById("scheduler-table-body");
    tableBody.innerHTML = "";

    const scheduledApps = applicationsList.filter(a => a.status === "scheduled");

    if (scheduledApps.length === 0) {
        tableBody.innerHTML = `<tr><td colspan="7" style="padding:1.5rem; text-align:center; color:var(--text-secondary);">No job applications active in scheduled pipeline queue.</td></tr>`;
        return;
    }

    scheduledApps.forEach(a => {
        // Calculate optimal date string
        const d = new Date();
        d.setDate(d.getDate() + 1);
        d.setHours(9, 0, 0, 0);
        
        tableBody.innerHTML += `
          <tr style="border-bottom:1px solid var(--border-glass);">
            <td style="padding:1rem;">#${a.id}</td>
            <td style="padding:1rem; font-weight:600;">${a.company}</td>
            <td style="padding:1rem;">${a.role}</td>
            <td style="padding:1rem; color:var(--primary-glow); font-weight:500;">${d.toLocaleString()}</td>
            <td style="padding:1rem;">US/Eastern (Mid-week Peak)</td>
            <td style="padding:1rem;"><span style="color:var(--accent-purple); font-weight:600;"><i class="fa-solid fa-spinner fa-spin"></i> Queueing</span></td>
            <td style="padding:1.2rem; text-align:right;">
              <button onclick="runInstantApplication(${a.id})" class="custom-button" style="padding:0.5rem 1rem; font-size:0.8rem;">
                <i class="fa-solid fa-paper-plane"></i> Trigger Submission
              </button>
            </td>
          </tr>
        `;
    });
}

// 10. RENDER MOBILITY TRAJECTORY GRAPH (Innovation 5)
function renderMobilityGraph(data, filterMode = 'all') {
    window.currentGraphData = data;
    window.currentGraphFilter = filterMode;
    
    const container = document.getElementById("graph-container");
    if (!container) return;
    container.innerHTML = "";
    
    // Position coordinates aligned to all 9 matching job roles and core technical skills
    const nodeCoords = {
        // Foundation Languages & Competencies (Col 1)
        "Python": { x: 60, y: 80, type: "skill" },
        "SQL": { x: 60, y: 180, type: "skill" },
        "Java": { x: 60, y: 280, type: "skill" },
        "C++": { x: 60, y: 380, type: "skill" },
        "Ruby": { x: 60, y: 480, type: "skill" },
        "Prompting": { x: 60, y: 580, type: "skill" },

        // Frameworks, Cloud & AI Tools (Col 2)
        "React": { x: 220, y: 60, type: "skill" },
        "PyTorch": { x: 220, y: 150, type: "skill" },
        "RAG": { x: 220, y: 240, type: "skill" },
        "OpenAI": { x: 220, y: 330, type: "skill" },
        "AWS": { x: 220, y: 420, type: "skill" },
        "CUDA": { x: 220, y: 510, type: "skill" },
        "Docker": { x: 220, y: 600, type: "skill" },
        "Spring Boot": { x: 320, y: 290, type: "skill" },
        "G-Eval": { x: 320, y: 560, type: "skill" },

        // Entry & Foundation Engineering Roles (Col 3)
        "Full Stack Engineer": { x: 420, y: 80, type: "role" },
        "Data Analyst": { x: 420, y: 210, type: "role" },
        "Junior SDE": { x: 420, y: 340, type: "role" },
        "Backend Engineer": { x: 420, y: 470, type: "role" },

        // Mid-Level & Core Matching Job Roles (Col 4)
        "LLM Prompt Engineer": { x: 640, y: 70, type: "role" },
        "AI Consultant": { x: 640, y: 180, type: "role" },
        "Data Scientist": { x: 640, y: 290, type: "role" },
        "Software Development Engineer": { x: 640, y: 400, type: "role" },
        "Autonomous Vehicle Dev": { x: 640, y: 510, type: "role" },
        "Senior SDE": { x: 640, y: 610, type: "role" },

        // Senior, Leadership & Research Roles (Col 5)
        "Senior Research Scientist": { x: 880, y: 150, type: "role" },
        "Machine Learning Engineer": { x: 880, y: 300, type: "role" },
        "Tech Lead": { x: 880, y: 450, type: "role" },
        "Engineering Manager": { x: 880, y: 580, type: "role" }
    };

    // Dynamic coordinate assignment fallback for any missing nodes in database
    let dynamicSkillX = 60;
    let dynamicSkillY = 700;
    let dynamicRoleX = 420;
    let dynamicRoleY = 700;
    
    data.forEach(edge => {
        [edge.source, edge.target].forEach(nodeName => {
            if (!nodeCoords[nodeName]) {
                const isSkill = (edge.type === "skill-to-role" && nodeName === edge.source) || (edge.type === "skill-to-skill");
                if (isSkill) {
                    nodeCoords[nodeName] = { x: dynamicSkillX, y: dynamicSkillY, type: "skill" };
                    dynamicSkillY += 60;
                    if (dynamicSkillY > 1200) {
                        dynamicSkillY = 700;
                        dynamicSkillX += 200;
                    }
                } else {
                    nodeCoords[nodeName] = { x: dynamicRoleX, y: dynamicRoleY, type: "role" };
                    dynamicRoleY += 80;
                    if (dynamicRoleY > 1200) {
                        dynamicRoleY = 700;
                        dynamicRoleX += 280;
                    }
                }
            }
        });
    });

    const maxDynamicY = Math.max(dynamicSkillY, dynamicRoleY, 680);
    container.style.minHeight = (maxDynamicY + 80) + "px";

    // Filter edges based on user selection to reduce visual clutter
    const filteredEdges = data.filter(edge => {
        if (filterMode === 'all') return true;
        return edge.type === filterMode;
    });

    // Draw SVG connections
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("width", "100%");
    svg.setAttribute("height", maxDynamicY + 80);
    svg.style.position = "absolute";
    svg.style.top = "0";
    svg.style.left = "0";
    svg.style.zIndex = "1";
    container.appendChild(svg);

    // Track all SVG paths and DOM nodes for Obsidian-style focus on hover
    const pathElements = [];
    const nodeElements = {};

    // Draw connecting paths (Edges)
    filteredEdges.forEach(edge => {
        const start = nodeCoords[edge.source];
        const end = nodeCoords[edge.target];
        
        if (start && end) {
            const line = document.createElementNS("http://www.w3.org/2000/svg", "path");
            
            // Draw a beautiful curved line
            const dx = end.x - start.x;
            const dy = end.y - start.y;
            const dr = Math.sqrt(dx * dx + dy * dy) * 1.5; // curvature
            
            line.setAttribute("d", `M${start.x},${start.y} A${dr},${dr} 0 0,1 ${end.x},${end.y}`);
            
            // Softer default opacity to eliminate "spaghetti graph" clutter
            const defaultColor = edge.type === "skill-to-role" ? "rgba(56, 189, 248, 0.16)" : "rgba(168, 85, 247, 0.22)";
            const defaultWidth = Math.min(4, 1.2 + edge.weight / 6);
            
            line.setAttribute("stroke", defaultColor);
            line.setAttribute("stroke-width", defaultWidth);
            line.setAttribute("fill", "none");
            line.setAttribute("marker-end", "url(#arrow)");
            line.style.transition = "all 0.3s ease";
            
            svg.appendChild(line);
            pathElements.push({
                path: line,
                source: edge.source,
                target: edge.target,
                type: edge.type,
                defaultColor: defaultColor,
                defaultWidth: defaultWidth
            });
        }
    });

    // Draw nodes on top
    for (let name in nodeCoords) {
        // Only draw nodes that actually participate in at least one visible edge in this filter mode
        const participates = filteredEdges.some(e => e.source === name || e.target === name);
        if (!participates) continue;

        const coord = nodeCoords[name];
        const node = document.createElement("div");
        node.className = "node-group";
        node.style.left = `${coord.x - 40}px`;
        node.style.top = `${coord.y - 15}px`;
        node.style.zIndex = "5";
        node.style.transition = "all 0.3s cubic-bezier(0.16, 1, 0.3, 1)";
        
        if (coord.type === "skill") {
            const hasResumeSkills = window.currentUploadedSkills && window.currentUploadedSkills.length > 0;
            const isMissing = hasResumeSkills && !window.currentUploadedSkills.some(s => s.toLowerCase() === name.toLowerCase());

            if (isMissing) {
                node.style.borderLeft = "3px dashed var(--accent-amber)";
                node.style.boxShadow = "0 4px 15px rgba(245, 158, 11, 0.15)";
                node.innerHTML = `<i class="fa-solid fa-circle-exclamation" style="color:var(--accent-amber); margin-right:6px;"></i> <span style="color:var(--text-secondary)">${name} <span style="font-size:0.65rem; opacity:0.75">(Missing)</span></span>`;
            } else if (hasResumeSkills) {
                node.style.borderLeft = "3px solid var(--accent-emerald)";
                node.style.boxShadow = "0 4px 15px rgba(16, 185, 129, 0.15)";
                node.innerHTML = `<i class="fa-solid fa-check-circle" style="color:var(--accent-emerald); margin-right:6px;"></i> ${name}`;
            } else {
                node.style.borderLeft = "3px solid var(--primary-glow)";
                node.style.boxShadow = "0 4px 15px rgba(56, 189, 248, 0.15)";
                node.innerHTML = `<i class="fa-solid fa-code" style="color:var(--primary-glow); margin-right:6px;"></i> ${name}`;
            }
        } else {
            node.style.borderLeft = "3px solid var(--accent-purple)";
            node.style.boxShadow = "0 4px 15px rgba(168, 85, 247, 0.15)";
            node.innerHTML = `<i class="fa-solid fa-briefcase" style="color:var(--accent-purple); margin-right:6px;"></i> ${name}`;
        }
        
        // Obsidian-Style Focus on Hover (Highlight connected, dim background noise)
        node.onmouseenter = () => {
            const connectedNames = new Set([name]);
            
            pathElements.forEach(item => {
                if (item.source === name || item.target === name) {
                    connectedNames.add(item.source);
                    connectedNames.add(item.target);
                    item.path.setAttribute("stroke", item.type === "skill-to-role" ? "#38bdf8" : "#c084fc");
                    item.path.setAttribute("stroke-width", "3.5");
                    item.path.style.opacity = "1";
                    item.path.style.filter = `drop-shadow(0 0 8px ${item.type === "skill-to-role" ? "rgba(56, 189, 248, 0.8)" : "rgba(168, 85, 247, 0.8)"})`;
                } else {
                    item.path.style.opacity = "0.04";
                    item.path.style.filter = "none";
                }
            });

            for (let nName in nodeElements) {
                if (connectedNames.has(nName)) {
                    nodeElements[nName].style.opacity = "1";
                    nodeElements[nName].style.transform = "scale(1.08)";
                    nodeElements[nName].style.zIndex = "10";
                    nodeElements[nName].style.boxShadow = nodeCoords[nName].type === "skill"
                        ? "0 8px 25px rgba(56, 189, 248, 0.4)"
                        : "0 8px 25px rgba(168, 85, 247, 0.4)";
                } else {
                    nodeElements[nName].style.opacity = "0.18";
                    nodeElements[nName].style.transform = "scale(0.94)";
                    nodeElements[nName].style.zIndex = "4";
                    nodeElements[nName].style.boxShadow = "none";
                }
            }
        };

        node.onmouseleave = () => {
            pathElements.forEach(item => {
                item.path.setAttribute("stroke", item.defaultColor);
                item.path.setAttribute("stroke-width", item.defaultWidth);
                item.path.style.opacity = "1";
                item.path.style.filter = "none";
            });

            for (let nName in nodeElements) {
                nodeElements[nName].style.opacity = "1";
                nodeElements[nName].style.transform = "scale(1)";
                nodeElements[nName].style.zIndex = "5";
                nodeElements[nName].style.boxShadow = nodeCoords[nName].type === "skill"
                    ? "0 4px 15px rgba(56, 189, 248, 0.15)"
                    : "0 4px 15px rgba(168, 85, 247, 0.15)";
            }
        };
        
        node.onclick = () => {
            alert(`Trajectory Node: '${name}' (${coord.type.toUpperCase()})\nClicking traces active job applications matching this competency path.`);
        };
        
        container.appendChild(node);
        nodeElements[name] = node;
    }
}

// Generate dynamic trajectory graph for a scraped job
function renderDynamicTrajectoryGraph(job) {
    const data = [];
    const roleName = job.role || "Target Role";
    
    // Add matched skills
    if (job.match_results && job.match_results.core_skills_matched) {
        job.match_results.core_skills_matched.forEach(skill => {
            data.push({ source: skill, target: roleName, type: "skill-to-role", weight: 1 });
        });
    }
    
    // Add missing skills
    if (job.match_results && job.match_results.core_skills_missing) {
        job.match_results.core_skills_missing.forEach(skill => {
            data.push({ source: skill, target: roleName, type: "skill-to-role", weight: 0.5 });
        });
    }
    
    renderMobilityGraph(data, 'all');
}

// Graph filter toggle function
function filterGraph(mode) {
    document.querySelectorAll(".graph-filter-btn").forEach(btn => {
        btn.style.background = "transparent";
        btn.style.color = "var(--text-secondary)";
        btn.style.boxShadow = "none";
    });
    const activeBtnId = mode === 'all' ? 'filter-all' : (mode === 'role-to-role' ? 'filter-role' : 'filter-skill');
    const activeBtn = document.getElementById(activeBtnId);
    if (activeBtn) {
        activeBtn.style.background = "var(--primary-glow)";
        activeBtn.style.color = "#fff";
        activeBtn.style.boxShadow = "0 0 12px rgba(56, 189, 248, 0.4)";
    }
    if (window.currentGraphData) {
        renderMobilityGraph(window.currentGraphData, mode);
    }
}

// --- ONLINE JOB CRAWLER & SEARCH ENGINE ---
let allCrawlerJobs = [];
let crawlerCurrentPage = 1;
let currentCrawlerResumeText = "";
const CRAWLER_PAGE_SIZE = 10;

async function triggerOnlineCrawlerSearch() {
    const kwInput = document.getElementById("crawler-keywords");
    const keywords = kwInput.value ? kwInput.value.trim() : "";
    if (!keywords) {
        alert("Please enter search keywords (e.g. Python Developer).");
        return;
    }

    // Attempt to grab resume text from the RAG tab input if available
    const resumeText = document.getElementById("resume-text").value;
    
    loadingOverlay.querySelector("h3").innerText = `Crawling and Scraping '${keywords}'...`;
    loadingOverlay.style.display = "flex";

    try {
        const res = await fetch("/api/search-and-match", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                keywords: keywords,
                resume_text: resumeText || ""
            })
        });
        
        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || "Crawl failed");
        }
        
        const data = await res.json();
        
        // Show/Update stats row
        document.getElementById("crawler-stats-row").style.display = "grid";
        document.getElementById("crawler-stat-found").innerText = data.total_fetched;
        document.getElementById("crawler-stat-matched").innerText = data.total_matched;
        document.getElementById("crawler-stat-status").innerText = "Crawled Data Feeds";
        document.getElementById("crawler-stat-status").style.color = "var(--primary-glow)";
        
        // Hide placeholder
        document.getElementById("crawler-placeholder").style.display = "none";
        
        // Render jobs list
        allCrawlerJobs = data.jobs;
        crawlerCurrentPage = 1;
        currentCrawlerResumeText = resumeText;
        document.getElementById("crawler-results-list").innerHTML = "";
        
        renderCrawlerJobsBatch();
    } catch (e) {
        alert("Crawler Error: " + e.message);
    } finally {
        loadingOverlay.querySelector("h3").innerText = "Executing Sequential Agent Pipeline...";
        loadingOverlay.style.display = "none";
    }
}

function renderCrawlerJobsBatch() {
    const listContainer = document.getElementById("crawler-results-list");
    const startIndex = (crawlerCurrentPage - 1) * CRAWLER_PAGE_SIZE;
    const endIndex = startIndex + CRAWLER_PAGE_SIZE;
    const jobsBatch = allCrawlerJobs.slice(startIndex, endIndex);
    
    if (allCrawlerJobs.length === 0) {
        listContainer.innerHTML = `<div style="text-align:center; padding: 2rem; color:var(--text-secondary);">No job listings found for those keywords. Try another search.</div>`;
        return;
    }
    
    jobsBatch.forEach((job, batchIdx) => {
        const idx = startIndex + batchIdx;
        const pct = job.match_percentage;
        const card = document.createElement("div");
        card.className = "glass-panel";
        card.style.padding = "1.8rem";
        card.style.display = "flex";
        card.style.flexDirection = "column";
        card.style.gap = "1.2rem";
        card.style.background = "rgba(15, 23, 42, 0.45)";
        card.style.border = "1px solid var(--border-glass)";
        card.style.borderTop = "1px solid rgba(255,255,255,0.15)";
        card.style.borderRadius = "16px";
        card.style.marginBottom = "1.6rem";
        
        // Header
        const header = document.createElement("div");
        header.style.display = "flex";
        header.style.justifyContent = "space-between";
        header.style.alignItems = "flex-start";
        
        const titleSec = document.createElement("div");
        titleSec.innerHTML = `
            <h4 style="font-size:1.15rem; color:var(--text-primary); margin-bottom:0.25rem;">${job.role}</h4>
            <div style="font-size:0.85rem; color:var(--text-secondary); display:flex; gap:1rem; align-items:center; flex-wrap:wrap; margin-top:0.4rem;">
                <span><i class="fa-solid fa-building" style="color:var(--accent-purple); margin-right:4px;"></i> ${job.company}</span>
                <span><i class="fa-solid fa-globe" style="color:var(--primary-glow); margin-right:4px;"></i> ${job.source}</span>
                <span><i class="fa-solid fa-clock" style="margin-right:4px;"></i> ${job.listing_age_days} days ago</span>
            </div>
        `;
        
        const scoreSec = document.createElement("div");
        scoreSec.style.display = "flex";
        scoreSec.style.flexDirection = "column";
        scoreSec.style.alignItems = "center";
        
        if (currentCrawlerResumeText && currentCrawlerResumeText.trim().length > 20) {
            scoreSec.innerHTML = `
                <div style="width: 58px; height: 58px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 1rem; font-weight: 800; color: var(--text-primary); background: radial-gradient(circle, var(--bg-main) 62%, transparent 100%), conic-gradient(${pct >= 70 ? 'var(--accent-emerald)' : 'var(--primary-glow)'} 0deg, var(--accent-purple) ${pct * 3.6}deg, var(--bg-pill) ${pct * 3.6}deg 360deg); border: 2px solid var(--border-glass); box-shadow: 0 0 15px rgba(56,189,248,0.25);">${pct}%</div>
                <span style="font-size: 0.75rem; font-weight: 600; color: var(--text-secondary); margin-top: 0.4rem; text-transform: uppercase; letter-spacing: 0.05em;">Match</span>
            `;
        } else {
            scoreSec.innerHTML = `
                <span class="match-tag" style="background:rgba(255,255,255,0.05); color:var(--text-secondary);">No Resume</span>
            `;
        }
        
        header.appendChild(titleSec);
        header.appendChild(scoreSec);
        card.appendChild(header);
        
        // JD snippet
        const jdSnippet = document.createElement("div");
        jdSnippet.style.fontSize = "0.88rem";
        jdSnippet.style.color = "var(--text-secondary)";
        jdSnippet.style.lineHeight = "1.6";
        jdSnippet.style.background = "rgba(7, 10, 18, 0.6)";
        jdSnippet.style.border = "1px solid rgba(255,255,255,0.05)";
        jdSnippet.style.padding = "1rem 1.2rem";
        jdSnippet.style.borderRadius = "12px";
        jdSnippet.innerText = job.jd.length > 260 ? job.jd.slice(0, 260) + "..." : job.jd;
        card.appendChild(jdSnippet);
        
        // Ghost Score Alert (clickable for full parameter breakdown)
        if (job.ghost_report) {
            const gScore = job.ghost_report.ghost_score;
            const pal = getGhostRiskPalette(gScore);
            const ghostAlert = document.createElement("div");
            ghostAlert.style.cssText = `background:${pal.bg}; border:1px solid ${pal.border}; padding:0.6rem 0.85rem; border-radius:8px; font-size:0.78rem; color:${pal.color}; cursor:pointer; display:flex; justify-content:space-between; align-items:center; gap:0.5rem; flex-wrap:wrap;`;
            ghostAlert.title = "Click to inspect detailed Ghost Risk parameters";
            ghostAlert.onclick = () => openGhostRiskModal(job.ghost_report, job.company, job.role);
            ghostAlert.innerHTML = `<span><i class="fa-solid fa-ghost"></i> <strong>Ghost-Job Risk (${gScore}%):</strong> ${escapeHtml((job.ghost_report.indicators || []).join(" | "))}</span><span style="font-size:0.7rem; text-decoration:underline;">Details</span>`;
            card.appendChild(ghostAlert);
        }
        
        // Core & Preferred Skills matched/missing
        if (currentCrawlerResumeText && currentCrawlerResumeText.trim().length > 20 && job.match_results) {
            const crawlerSkillsHtml = buildSkillGroupsHtml(job.match_results, { compact: true, maxPerGroup: 4 });
            if (crawlerSkillsHtml) {
                const skillsSec = document.createElement("div");
                skillsSec.style.display = "flex";
                skillsSec.style.flexDirection = "column";
                skillsSec.style.gap = "0.45rem";
                skillsSec.innerHTML = crawlerSkillsHtml;
                card.appendChild(skillsSec);
            }
        }
        
        // Actions
        const actions = document.createElement("div");
        actions.style.display = "flex";
        actions.style.justifyContent = "space-between";
        actions.style.alignItems = "center";
        actions.style.marginTop = "0.5rem";
        
        actions.innerHTML = `
            <a href="${job.url}" target="_blank" class="resource-link" style="font-size:0.85rem;">
                <i class="fa-solid fa-up-right-from-square"></i> View Original Listing
            </a>
            <div style="display:flex; gap:0.8rem;">
                <button class="custom-button" id="btn-traj-${idx}" style="padding:0.6rem 1.4rem; font-size:0.85rem; border-radius:10px; background: rgba(56,189,248,0.1); border: 1px solid var(--primary-glow); color: var(--primary-glow);">
                    <i class="fa-solid fa-code-branch"></i> View Trajectory
                </button>
                <button class="custom-button" id="btn-add-pipeline-${idx}" style="padding:0.6rem 1.4rem; font-size:0.85rem; border-radius:10px;">
                    <i class="fa-solid fa-plus"></i> Import & Evaluate Role
                </button>
            </div>
        `;
        card.appendChild(actions);
        listContainer.appendChild(card);
        
        // Render Trajectory Logic
        document.getElementById(`btn-traj-${idx}`).onclick = () => {
            renderDynamicTrajectoryGraph(job);
            switchTab("tab-graph", document.querySelector('[onclick*="tab-graph"]'));
        };
        
        // Add to pipeline logic
        document.getElementById(`btn-add-pipeline-${idx}`).onclick = () => {
            // Fill details in RAG Matcher tab
            document.getElementById("jd-company").value = job.company;
            document.getElementById("jd-role").value = job.role;
            document.getElementById("jd-text").value = job.jd;
            document.getElementById("jd-url").value = job.url;
            
            currentJdText = job.jd;
            
            // Switch to RAG tab and alert
            switchTab("tab-rag", document.querySelector('[onclick*="tab-rag"]'));
            alert(`Job filled in Multi-Agent Matcher tab! Feel free to run matching or cover-letter agents now.`);
        };
    });

    const loadMoreBtn = document.getElementById("crawler-load-more");
    if (allCrawlerJobs.length > endIndex) {
        loadMoreBtn.style.display = "block";
    } else {
        loadMoreBtn.style.display = "none";
    }
}

function loadMoreCrawler() {
    crawlerCurrentPage++;
    renderCrawlerJobsBatch();
}

// --- THEME ENGINE (LIGHT & DARK MODE) ---
function initTheme() {
    const savedTheme = localStorage.getItem('smartapply-theme') || 'dark';
    document.documentElement.setAttribute('data-theme', savedTheme);
    updateThemeIcon(savedTheme);
}

function toggleTheme() {
    const currentTheme = document.documentElement.getAttribute('data-theme') || 'dark';
    const newTheme = currentTheme === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', newTheme);
    localStorage.setItem('smartapply-theme', newTheme);
    updateThemeIcon(newTheme);
    console.log("Theme switched to:", newTheme);
}

function updateThemeIcon(theme) {
    const icon = document.getElementById('theme-icon');
    if (icon) {
        if (theme === 'light') {
            icon.className = 'fa-solid fa-moon';
            icon.style.color = 'var(--accent-purple)';
        } else {
            icon.className = 'fa-solid fa-sun';
            icon.style.color = 'var(--accent-amber)';
        }
    }
}

// Explicitly bind to window object for HTML onclick compatibility
window.initTheme = initTheme;
window.toggleTheme = toggleTheme;
window.updateThemeIcon = updateThemeIcon;

// Initialize theme immediately
initTheme();

// --- AI-TAILORED RESUME ENGINE (MATCHER & KANBAN) ---
function copyTailoredResume() {
    const textarea = document.getElementById("result-tailored-resume");
    if (!textarea || !textarea.value) return;
    navigator.clipboard.writeText(textarea.value).then(() => {
        alert("Tailored Resume copied to clipboard! Ready to paste into application or Word/Docs.");
    }).catch(() => {
        textarea.select();
        document.execCommand("copy");
        alert("Tailored Resume copied to clipboard!");
    });
}

async function openTailoredResumeModal(company, role, jdText) {
    const modal = document.getElementById("resume-modal-overlay");
    if (!modal) return;
    modal.style.display = "flex";
    
    document.getElementById("modal-resume-title").innerText = `AI-Tailored Resume: ${company} - ${role}`;
    document.getElementById("modal-tailored-textarea").value = `Generating ATS-optimized resume for ${company} (${role})...\nPrioritizing verified Core evidence and mirroring exact JD phrasing without fake keyword stuffing...`;
    
    const resumeText = document.getElementById("resume-text") ? document.getElementById("resume-text").value : "";
    
    try {
        const res = await fetch("/api/generate-tailored-resume", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                resume_text: resumeText,
                jd_text: jdText || "",
                company: company,
                role: role
            })
        });
        const data = await res.json();
        
        if (data && data.tailored_resume) {
            document.getElementById("modal-tailored-textarea").value = data.tailored_resume;
            
            const skillsContainer = document.getElementById("modal-resume-skills");
            if (skillsContainer) {
                const origLabel = data.original_match_score && data.original_match_score !== "N/A" ? `${data.original_match_score} → ` : "";
                const scoreLabel = `${origLabel}${data.ats_alignment_score || "Verified"}`;
                const coreHighlighted = data.core_skills_highlighted || [];
                const prefHighlighted = data.preferred_skills_highlighted || [];
                skillsContainer.innerHTML = `<span class="match-tag" style="background: rgba(16, 185, 129, 0.15); color: var(--accent-emerald); border-color: rgba(16, 185, 129, 0.3);">ATS Score: ${escapeHtml(scoreLabel)}</span> <span class="match-tag" style="background: rgba(56, 189, 248, 0.2); color: #fff; border: 1px solid var(--primary-glow); margin-left: 0.4rem;">Ready for PDF Download</span>`;
                coreHighlighted.slice(0, 4).forEach(s => {
                    skillsContainer.innerHTML += `<span class="skill-badge matched" style="padding: 0.2rem 0.5rem; font-size: 0.72rem;"><i class="fa-solid fa-square-check"></i> Verified Core: ${escapeHtml(s)}</span>`;
                });
                prefHighlighted.slice(0, 3).forEach(s => {
                    skillsContainer.innerHTML += `<span class="skill-badge preferred-matched" style="padding: 0.2rem 0.5rem; font-size: 0.72rem;"><i class="fa-solid fa-circle-check"></i> Verified Preferred: ${escapeHtml(s)}</span>`;
                });
            }
        } else {
            document.getElementById("modal-tailored-textarea").value = "Failed to generate tailored resume. Please check server logs.";
        }
    } catch (e) {
        document.getElementById("modal-tailored-textarea").value = `Error generating tailored resume: ${e.message}`;
    }
}

function closeTailoredResumeModal() {
    const modal = document.getElementById("resume-modal-overlay");
    if (modal) modal.style.display = "none";
}

function copyModalTailoredResume() {
    const textarea = document.getElementById("modal-tailored-textarea");
    if (!textarea || !textarea.value) return;
    navigator.clipboard.writeText(textarea.value).then(() => {
        alert("Tailored Resume copied to clipboard!");
    }).catch(() => {
        textarea.select();
        document.execCommand("copy");
        alert("Tailored Resume copied to clipboard!");
    });
}

window.copyTailoredResume = copyTailoredResume;
window.openTailoredResumeModal = openTailoredResumeModal;
window.closeTailoredResumeModal = closeTailoredResumeModal;
window.copyModalTailoredResume = copyModalTailoredResume;

async function downloadTailoredResumePDF(isModal = false) {
    const textarea = document.getElementById(isModal ? "modal-tailored-textarea" : "result-tailored-resume");
    if (!textarea || !textarea.value) {
        alert("Please wait for the resume to generate before downloading!");
        return;
    }
    
    let company = "Company";
    let role = "Role";
    if (isModal) {
        const titleEl = document.getElementById("modal-resume-title");
        if (titleEl && titleEl.innerText.includes(": ")) {
            const parts = titleEl.innerText.split(": ")[1].split(" - ");
            company = parts[0] || "Company";
            role = parts[1] || "Role";
        }
    } else {
        const companyEl = document.getElementById("jd-company") || document.getElementById("result-company-role");
        const roleEl = document.getElementById("jd-role");
        if (companyEl) company = companyEl.value || companyEl.innerText || "Company";
        if (roleEl) role = roleEl.value || roleEl.innerText || "Role";
    }
    
    const btn = event ? event.currentTarget : null;
    const oldText = btn ? btn.innerHTML : "";
    if (btn) btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Generating PDF...`;
    
    try {
        const res = await fetch("/api/download-tailored-resume-pdf", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                tailored_resume: textarea.value,
                company: company,
                role: role
            })
        });
        
        if (!res.ok) throw new Error("Server failed to generate PDF document.");
        
        const blob = await res.blob();
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        const cleanCompany = company.replace(/[^a-zA-Z0-9]/g, "_");
        const cleanRole = role.replace(/[^a-zA-Z0-9]/g, "_");
        a.download = `${cleanCompany}_${cleanRole}_Tailored_Resume.pdf`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        window.URL.revokeObjectURL(url);
    } catch (e) {
        alert("PDF Generation error: " + e.message);
    } finally {
        if (btn) btn.innerHTML = oldText || `<i class="fa-solid fa-file-pdf"></i> Download (.PDF)`;
    }
}

function downloadModalTailoredResumePDF() {
    return downloadTailoredResumePDF(true);
}

window.downloadTailoredResumePDF = downloadTailoredResumePDF;
window.downloadModalTailoredResumePDF = downloadModalTailoredResumePDF;
