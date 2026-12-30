# PitchCheck.ai — AI-Powered Startup Idea Validation Platform

**Turn startup ideas into evidence-backed opportunities.**

PitchCheck.ai is an executive-ready, AI-powered startup validation platform developed during the **Infosys Springboard Virtual Internship 0.7**. It transforms early-stage startup concepts into structured, source-grounded evaluations using a coordinated multi-agent LangGraph pipeline, an interactive dual-mode **AI Startup Advisor (Agent 07)**, and a print-ready **Executive PDF Report Generator**.

<p align="center">
  <a href="https://pitchcheck-ai.onrender.com"><img src="https://img.shields.io/badge/Live%20Demo-PitchCheck.ai-6846BB?style=for-the-badge" alt="Live Demo"></a>
  <img src="https://img.shields.io/badge/Infosys%20Springboard-Virtual%20Internship%200.7-007CC3?style=for-the-badge" alt="Infosys Springboard Virtual Internship 0.7">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/LangGraph-Orchestration-1C7C54?style=flat-square" alt="LangGraph">
  <img src="https://img.shields.io/badge/AI-7%20Specialized%20Agents-7C5CFF?style=flat-square" alt="7 Specialized Agents">
  <img src="https://img.shields.io/badge/Frontend-Vanilla%20ES%20Modules-F7DF1E?style=flat-square&logo=javascript&logoColor=black" alt="Vanilla JS">
  <img src="https://img.shields.io/badge/Persistence-SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white" alt="SQLite">
  <img src="https://img.shields.io/badge/Deployment-Render-46E3B7?style=flat-square&logo=render&logoColor=black" alt="Render">
</p>

<p align="center">
  <strong><a href="https://pitchcheck-ai.onrender.com">Launch PitchCheck.ai →</a></strong> ·
  <strong><a href="https://pitchcheck-ai.onrender.com/docs">Interactive API Docs (Swagger UI) →</a></strong>
</p>

---

## Table of Contents

- [About the Internship Project](#about-the-internship-project)
- [Overview & Problem Statement](#overview--problem-statement)
- [Key Capabilities](#key-capabilities)
- [Multi-Agent Architecture (Agents 01–07)](#multi-agent-architecture-agents-0107)
- [System Architecture & Data Flow](#system-architecture--data-flow)
- [Evidence Grounding, Provenance & Reliability](#evidence-grounding-provenance--reliability)
- [Executive SaaS Frontend & PDF Report Generator](#executive-saas-frontend--pdf-report-generator)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Getting Started (Local Setup)](#getting-started-local-setup)
- [API Reference](#api-reference)
- [Testing & Code Quality](#testing--code-quality)
- [Deployment](#deployment)
- [Design Principles](#design-principles)
- [Roadmap](#roadmap)
- [Limitations](#limitations)
- [Contributing & License](#contributing--license)

---

## About the Internship Project

This platform was designed, architected, and built as part of the **Infosys Springboard Virtual Internship 0.7**.

The project demonstrates production-oriented AI engineering practices including:

- Multi-agent orchestration with **LangGraph** and typed **Pydantic v2** data contracts.
- Live web research grounding with canonical source provenance and zero-hallucination guardrails.
- Resilient LLM provider routing (**Google Gemini** with automatic **Groq** fallback, structured-output repair, and partial recovery).
- SQLite evaluation persistence powering an on-demand **Dual-Mode (Voice + Text) Startup Advisor**.
- A zero-framework, executive-grade SaaS frontend with interactive evidence drawers, market/risk visualizations, and print-ready PDF report export.

---

## Overview & Problem Statement

Early-stage founders typically juggle disconnected tools to validate an idea—searching for market reports, mapping competitors, estimating TAM/SAM/SOM, brainstorming risks, scoping an MVP, and drafting a go-to-market plan. Generic single-prompt AI tools often hallucinate market sizes, invent competitor URLs, and blur verified facts with speculation.

**PitchCheck.ai solves this by separating research, evidence consolidation, strategic synthesis, and founder advisory into specialized, contract-validated stages:**

1. **Research before strategy:** Independent research agents retrieve live web evidence before strategic agents synthesize recommendations.
2. **Evidence before conclusions:** Every factual claim retains canonical source IDs, publisher domains, and verbatim excerpts—strictly separated from analytical inferences and unverified assumptions.
3. **Deterministic sizing over guessed numbers:** Numerical TAM/SAM/SOM calculations are computed deterministically in Python from extracted, currency- and geography-checked evidence.
4. **Interactive decision support:** Founders can inspect every source in a slide-over drawer, interrogate their saved evaluation via voice or text with **Agent 07 (AI Advisor)**, and export a clean **Executive PDF Report**.

---

## Key Capabilities

| Capability                                  | Description                                                                                                                                                                                                                                                                                                               |
| ------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Pre-Flight Input Validation**             | Deterministic validation (`POST /api/v2/evaluations/validate`) catches gibberish, numeric/symbol-only inputs, and prompt-injection attempts while accepting natural-language geographies (e.g., _"Tier-2 cities across India"_, _"Mysuru, Karnataka"_) and flexible customer segments.                                    |
| **Two-Phase Six-Agent Evaluation**          | Phase 1 runs Agents 01–03 in parallel for live web research; a canonical aggregation & digest layer consolidates evidence; Phase 2 runs Agents 04–06 sequentially (`SWOT → MVP → GTM`) for stable, quota-safe synthesis.                                                                                                  |
| **Canonical Evidence & Provenance**         | Deduplicates sources across agents with deterministic canonical IDs (`csrc_*`), claim IDs (`clm_*`), 6-tier evidence classification, and cross-agent consistency auditing.                                                                                                                                                |
| **Resilient LLM Routing**                   | Primary **Google Gemini** with automatic **Groq** fallback, retry policies, workflow deadline awareness, concurrency budgets, structured-output JSON repair, and partial-section recovery.                                                                                                                                |
| **Dual-Mode AI Startup Advisor (Agent 07)** | Optional conversational advisor loaded directly from persisted SQLite evaluations—supporting **Text Chat** and **Browser-Native Voice** (continuous `SpeechRecognition` with 1.8s silence debounce + `speechSynthesis` TTS), `GO` / `VALIDATE` / `PIVOT` verdicts, 30-day action plans, and deterministic local fallback. |
| **Executive SaaS Dashboard**                | Summary-first agent cards, progressive disclosure accordions, publisher-domain citation pills, slide-over Evidence Drawer, proportional TAM/SAM/SOM bar chart, and 3×3 Impact × Likelihood Risk Priority Matrix.                                                                                                          |
| **One-Click Executive PDF Export**          | Sticky topbar **Export PDF Report** button and **Export Report** preview tab generating a clean, white-background A4/Letter PDF covering all 9 sections (including active AI Advisor Q&A and a deduplicated clickable Source Links appendix).                                                                             |

---

## Multi-Agent Architecture (Agents 01–07)

### Phase 1 — Parallel Research Agents

<details>
<summary><strong>Agent 01 — Startup Idea Research (Concept Brief)</strong></summary>

- Parses the founder's submission into structured concept framing: industry, geography, business model, problem, proposed solution, and target customer segments.
- Explicitly catalogs unverified assumptions and missing information.
- Plans targeted research queries and retrieves live web signals via Tavily across market, competitor, pain-point, pricing, and industry-trend categories.

</details>

<details>
<summary><strong>Agent 02 — Market Analysis & Sizing (Market Opportunity)</strong></summary>

- Performs natural-language canonical geography extraction (`country`, `target_regions`, `target_cities`) so country-wide evidence matches regional launch scopes while excluding unrelated countries.
- Extracts monetary figures (including Indian number formatting), CAGR, customer counts, and pricing/ARPU benchmarks.
- Applies a **6-tier evidence classification** (`VERIFIED`, `PARTIALLY_SUPPORTED`, `UNVERIFIED`, `CONFLICTING`, `INFERRED`, `ASSUMPTION`) with independent per-tier eligibility for TAM, SAM, and SOM.
- Computes deterministic TAM / SAM / SOM baselines (with Tier-B indicative fallback clearly labeled when secondary/industry reports are used) and detects source conflicts when geography, currency, period, and market definition match.

</details>

<details>
<summary><strong>Agent 03 — Competitor Analysis (Competitive Landscape)</strong></summary>

- Generates category-, industry-, customer-, and geography-oriented discovery queries rather than over-indexing on the startup's own name.
- Strictly validates competitor profiles against retrieved verbatim offering evidence and official vs. representative URLs.
- Retains players mentioned in retrieved sources that do not meet full offering-attribution rules separately as `candidate_alternatives` (`potential` / `adjacent`) with transparent verification limitations.

</details>

### Evidence Aggregation, Grounding & Supplemental Research

- **Canonical Aggregation (`backend/app/graph/aggregator.py`):** Merges Phase 1 outputs into a unified `AggregatedResearchBundle` with deterministic `csrc_*` source IDs, `clm_*` claim IDs, numeric fact consistency validation, and per-agent provenance counts.
- **Phase 2 Research Digest (`backend/app/graph/phase2_digest.py`):** Prioritizes high-value market sizing, pricing, competitor, and pain-point evidence within a structured prompt budget.
- **Shared Research Service (`backend/app/services/shared_research.py`):** Enables bounded, provenance-preserving supplemental research when Phase 2 agents detect topical evidence gaps.

### Phase 2 — Sequential Strategic Synthesis (`Agent 04 → Agent 05 → Agent 06`)

<details>
<summary><strong>Agent 04 — SWOT & Risk Analysis (Risks & SWOT)</strong></summary>

- Synthesizes a 4-quadrant SWOT analysis (Strengths, Weaknesses, Opportunities, Threats) grounded in canonical evidence references.
- Categorizes risks across 5 domains (Technical, Market, Financial, Operational, Regulatory) with severity, likelihood, impact, mitigation strategies, and qualitative priority ranking.

</details>

<details>
<summary><strong>Agent 05 — MVP Recommendations (MVP Roadmap)</strong></summary>

- Defines the initial MVP objective, problem/solution framing, early adopter profile, and explicit scope boundaries.
- Prioritizes features across 4 distinct tiers: **Must Have**, **Should Have**, **Could Have**, and **Deferred**—plus structured validation experiments with pass/fail criteria.

</details>

<details>
<summary><strong>Agent 06 — Go-To-Market Strategy (Go-to-Market)</strong></summary>

- Recommends initial market-entry strategy, launch geography, positioning & messaging, and prioritized acquisition channels.
- Strictly separates observed market pricing benchmarks (propagated from Phase 1) from unverified pricing hypotheses, alongside phased rollout milestones.

</details>

### Final Evaluation Composer, Cross-Agent Consistency & Persistence

- **Cross-Agent Consistency (`backend/app/agents/final_evaluation/consistency.py`):** Deterministically audits alignment across market, competitor, SWOT, MVP, GTM, and pricing sections.
- **Final Composer (`backend/app/agents/final_evaluation/composer.py`):** Assembles the complete `FinalEvaluationResponse` (11 sections + full research/LLM diagnostics) and persists completed evaluations in SQLite (`completed_evaluations`).

### On-Demand Advisory — Agent 07

<details>
<summary><strong>Agent 07 — Dual-Mode Startup Advisor (AI Advisor)</strong></summary>

- Operates as an independent advisory module loaded directly from a persisted `evaluation_id`—**never reruns Agents 01–06 or consumes Tavily credits**.
- **Session Brief (`POST /api/v1/evaluations/{evaluation_id}/advisor/session`):** Produces a `GO` / `VALIDATE` / `PIVOT` verdict, executive summary, top 3 risks, recommended MVP focus, 30-day 4-week action plan, confidence level, and verified canonical sources.
- **Conversational Q&A (`POST /api/v1/evaluations/{evaluation_id}/advisor/message`):** Classifies founder intent (`verdict`, `risks`, `mvp`, `gtm`, `pricing`, `general_chat`), maintains bounded conversation history (last 8 turns), returns both written `text_response` and natural TTS `spoken_response`, strips any unverified URLs server-side, and falls back deterministically if live LLMs are unavailable.
- **Modular Voice Layer (`frontend/js/advisor-voice.js`):** Uses browser-native `SpeechRecognition` (`continuous = true`, `interimResults = true`, 1.8s silence debounce timer, live transcript preview) and `window.speechSynthesis` with automatic mic/audio cleanup on mode or tab switch.

</details>

---

## System Architecture & Data Flow

![PitchCheck System Architecture](https://github.com/user-attachments/assets/3bbcf412-5d76-4e04-b980-5c5533796ff3)

```mermaid
flowchart TB
    U[Founder / User]
    UI[Executive SaaS Frontend<br/>Vanilla HTML / CSS / ES Modules]
    VAL[Pre-Flight Input Validator]
    API[FastAPI Backend]
    ORCH[LangGraph Two-Phase Orchestrator]

    subgraph P1["PHASE 1 — PARALLEL RESEARCH"]
        A1[Agent 01: Idea Research]
        A2[Agent 02: Market Analysis]
        A3[Agent 03: Competitor Analysis]
    end

    subgraph AGG["EVIDENCE AGGREGATION & PROVENANCE"]
        EP[Canonical Source & Claim Registry]
        DG[Phase 2 Research Digest]
    end

    subgraph P2["PHASE 2 — SEQUENTIAL STRATEGY"]
        A4[Agent 04: SWOT & Risk] --> A5[Agent 05: MVP Roadmap] --> A6[Agent 06: Go-to-Market]
    end

    subgraph FINAL["COMPOSITION, PERSISTENCE & ADVISORY"]
        COMP[Final Evaluation Composer & Consistency Audit]
        DB[(SQLite Evaluation Store)]
        A7[Agent 07: Dual-Mode AI Advisor<br/>Voice + Text]
        PDF[Executive PDF Report Generator<br/>9-Section Print Engine]
    end

    U --> UI --> VAL --> API --> ORCH
    ORCH --> A1 & A2 & A3
    A1 & A2 & A3 --> EP --> DG --> A4
    A6 --> COMP --> DB
    COMP --> API --> UI
    DB --> A7 <--> UI
    UI --> PDF
```

---

## Evidence Grounding, Provenance & Reliability

- **Zero-Fabrication Guardrails:** External search snippets are treated as evidence candidates, never assumed facts. Unsupported findings are filtered or explicitly marked as analytical inferences/assumptions.
- **Readable Publisher-Domain Citations:** The UI converts internal `csrc_*` references into clickable publisher-domain pills (e.g., `grandviewresearch.com`, `statista.com`) that open a slide-over **Evidence Drawer** displaying full title, verbatim snippet, validated external URL, reliability tier, and canonical ID.
- **LLM Provider Resilience:** `LLMFallbackService` routes requests to **Google Gemini** with automatic **Groq** failover, HTTP `Retry-After` handling, timeout-aware failover, JSON normalization/repair, partial structured-output recovery, and sanitized per-attempt telemetry.
- **CWD-Independent Configuration:** `load_backend_env()` resolves `backend/.env` explicitly relative to `backend/app/config/settings.py`, ensuring consistent API key loading regardless of the launch directory.

---

## Executive SaaS Frontend & PDF Report Generator

The frontend is built with **Vanilla JavaScript ES Modules**, semantic HTML5, and modular CSS (`styles.css`, `advisor.css`, `dashboard.css`) with zero framework overhead:

- **Product-Oriented Navigation:** `Full Evaluation`, `Overview`, `Concept Brief`, `Market Opportunity`, `Competitive Landscape`, `Risks & SWOT`, `MVP Roadmap`, `Go-to-Market`, `AI Advisor`, `Export Report`, `Evidence Library`, `Consistency`, and `Diagnostics`.
- **Summary-First Agent Cards:** Consistent agent headers, semantic status pills (`Succeeded` / `Partial` / `Failed` / `Pending`), KPI summary strips, and collapsible `<details>`/`<summary>` accordions for progressive disclosure.
- **Data-Driven Visualizations:**
  - **TAM / SAM / SOM Market Sizing Chart:** Proportional horizontal bar visualization rendering only actual positive values (never fabricating ratios or displaying unavailable tiers as zero).
  - **3×3 Risk Priority Matrix:** Impact × Likelihood grid plotting only risks with explicit backend coordinates.
- **Session Persistence:** Completed evaluations are cached in `localStorage` across page reloads, and founders can reopen **AI Advisor** for any persisted `evaluation_id` directly from the main page or via `/?evaluation_id=...`.
- **Executive PDF Report Export:**
  - Accessible anytime via the pinned **`Export PDF Report`** button in the sticky topbar or via the **`Export Report`** 9-section checklist tab.
  - Compiles a dedicated, white-background A4/Letter portrait layout (`#pitchcheck-print-root` + `@media print`) with zero web chrome, clean card pagination, active AI Advisor Q&A, and a final **Appendix — Source Links** containing only clean, deduplicated clickable URLs.

---

## Technology Stack

| Layer                 | Technologies                                                                                           |
| --------------------- | ------------------------------------------------------------------------------------------------------ |
| **Language**          | Python 3.11+                                                                                           |
| **Backend API**       | FastAPI, Uvicorn                                                                                       |
| **Orchestration**     | LangGraph                                                                                              |
| **Data Validation**   | Pydantic v2                                                                                            |
| **LLM Providers**     | Google Gemini (`google-genai`), Groq (`groq`)                                                          |
| **Web Research**      | Tavily Search API (`tavily-python`, `httpx`)                                                           |
| **Persistence**       | SQLite (`RunStore` / `completed_evaluations`)                                                          |
| **Frontend**          | HTML5, CSS3, Vanilla JavaScript (ES Modules), Web Speech API (`SpeechRecognition` & `speechSynthesis`) |
| **Testing & Linting** | Pytest, `pytest-asyncio`, Ruff                                                                         |
| **Packaging & Env**   | `uv`, `python-dotenv`, `pyproject.toml`                                                                |
| **Deployment**        | Render                                                                                                 |

---

## Project Structure

```text
AI-Startup-Idea-Validator/
├── backend/
│   ├── .env.example
│   ├── app/
│   │   ├── main.py                         # FastAPI routes (v1/v2 evaluations, Advisor, health, static mount)
│   │   ├── staging_main.py                 # App lifecycle, SQLite store, frontend StaticFiles mount
│   │   ├── agents/
│   │   │   ├── web_search/                 # Agent 01 — Startup Idea Research
│   │   │   ├── market_analysis/            # Agent 02 — Market Sizing, Classifier, Extractor
│   │   │   ├── competitor_analysis/        # Agent 03 — Competitor Discovery & Grounding
│   │   │   ├── swot_risk/                  # Agent 04 — SWOT & Risk Analysis
│   │   │   ├── mvp_recommendation/         # Agent 05 — MVP Roadmap
│   │   │   ├── gtm_strategy/               # Agent 06 — Go-To-Market Strategy
│   │   │   ├── startup_advisor/            # Agent 07 — Dual-Mode AI Startup Advisor
│   │   │   ├── final_evaluation/           # Final Composer & Cross-Agent Consistency
│   │   │   └── orchestrator/               # Submission & orchestration schemas
│   │   ├── config/                         # Settings & CWD-independent backend/.env loader
│   │   ├── core/                           # Error handlers & HTTP envelopes
│   │   ├── graph/                          # LangGraph builder, nodes, aggregator, phase2_digest, grounding
│   │   ├── pipeline/                       # SQLite RunStore & completed_evaluations persistence
│   │   ├── providers/                      # Gemini, Groq, Tavily, LLMFallbackService, structured_output, budgets
│   │   ├── schemas/                        # Shared Pydantic models & diagnostics
│   │   └── services/                       # input_validator, geography, shared_research, deduplication
│   └── tests/                              # 1,069+ unit & integration tests (agents, graph, providers, api)
├── frontend/
│   ├── index.html                          # Main SPA shell & sticky topbar
│   ├── favicon.svg / favicon.ico           # PitchCheck brand favicons
│   ├── css/
│   │   ├── styles.css                      # Core editorial design system
│   │   ├── advisor.css                     # Agent 07 dual-mode chat & voice styles
│   │   └── dashboard.css                   # Executive SaaS components, Evidence Drawer & @media print PDF layout
│   ├── js/
│   │   ├── bootstrap.js / runtime-config.js / config.js
│   │   ├── api.js / advisor-api.js         # Evaluation & Advisor API clients
│   │   ├── state.js / app.js / health.js   # State management & controller
│   │   ├── dom.js / ui_components.js       # Safe DOM helpers, Evidence Drawer, Charts, Risk Matrix
│   │   ├── render_workspace.js             # Two-phase execution status view
│   │   ├── render_report.js                # Master report orchestrator & navigation
│   │   ├── render_research.js              # Concept Brief, Market Opportunity & Competitive Landscape
│   │   ├── render_strategy.js              # Risks & SWOT, MVP Roadmap & Go-to-Market
│   │   ├── advisor.js / advisor-voice.js   # Agent 07 UI & modular browser speech controller
│   │   └── render_pdf_report.js            # 9-section print-ready Executive PDF Report generator
│   └── tests/                              # Frontend Node test suite
├── .env.example
├── pyproject.toml
├── uv.lock
├── README.md
└── LICENSE
```

---

## Getting Started (Local Setup)

### Prerequisites

- **Python 3.11+**
- **Git**
- **uv** (or standard `pip` / `venv`)
- API keys for **LIVE** research mode (optional for **DEMO** mode):
  - `GEMINI_API_KEY` (Google AI Studio)
  - `GROQ_API_KEY` (Groq Console — automatic fallback)
  - `TAVILY_API_KEY` (Tavily Search API)

### 1. Clone the Repository

```bash
git clone https://github.com/varada2404-web/AI-Startup-Idea-Validator.git
cd AI-Startup-Idea-Validator
```

### 2. Create Virtual Environment & Install Dependencies

Using `uv` (recommended):

```bash
uv sync
```

Or using standard Python `venv` (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 3. Configure Environment Variables

Create `backend/.env` using `backend/.env.example` (or `.env.example`) as a template:

```env
APP_MODE=live
GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
```

> **Security Note:** Never commit `.env` files or real API keys. Set `APP_MODE=demo` if you want to run locally with deterministic fixture data and zero external API usage.

### 4. Start the Application

From the repository root:

```bash
python -m uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

### 5. Open PitchCheck.ai

- **Web Application:** `http://127.0.0.1:8000`
- **Swagger UI (OpenAPI Docs):** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/api/v1/health`

---

## API Reference

| Method | Endpoint                                              | Description                                                                                                                                  |
| ------ | ----------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET`  | `/api/v1/health`                                      | Service health, active mode (`LIVE` / `DEMO`), and provider readiness.                                                                       |
| `POST` | `/api/v2/evaluations/validate`                        | Deterministic pre-flight input validation (idea, geography, customer).                                                                       |
| `POST` | `/api/v2/evaluations`                                 | Run the full six-agent two-phase evaluation and persist the result.                                                                          |
| `POST` | `/api/v1/evaluations/{evaluation_id}/advisor/session` | Load a persisted evaluation and generate the Agent 07 initial brief (`GO`/`VALIDATE`/`PIVOT`, risks, MVP focus, 30-day plan).                |
| `POST` | `/api/v1/evaluations/{evaluation_id}/advisor/message` | Ask a grounded follow-up question to Agent 07 (returns `text_response`, `spoken_response`, `action_items`, and verified `evidence_sources`). |

### Example Evaluation Request (`POST /api/v2/evaluations`)

```json
{
  "idea": "An on-demand B2B laundry and linen management platform for boutique hotels and hostels with automated pickup scheduling and per-kg pricing.",
  "target_geography": "India (primary launch focus: Mysuru, Bengaluru, and Surat)",
  "target_customer": "Boutique hotel and hostel operators managing 15–80 rooms"
}
```

> **Note on URL Encoding:** Evaluation IDs containing colons (e.g., `eval:pitch-...`) must be URL-encoded (`encodeURIComponent`) when calling the Agent 07 endpoints.

---

## Testing & Code Quality

### Backend Test Suite (Pytest)

```bash
python -m pytest -m "not live" -q
```

### Python Linting (Ruff)

```bash
python -m ruff check .
```

### Frontend Module Syntax Check

```bash
node --check frontend/js/app.js
node --check frontend/js/render_report.js
node --check frontend/js/render_pdf_report.js
```

---

## Deployment

PitchCheck.ai is deployed on **Render** (`https://pitchcheck-ai.onrender.com`), with FastAPI serving both the REST API and the static frontend assets.

Required production environment variables:

- `APP_MODE` (`live` or `demo`)
- `GEMINI_API_KEY`
- `GROQ_API_KEY`
- `TAVILY_API_KEY`

---

## Design Principles

1. **Evidence over assumptions:** External findings retain canonical source provenance and are clearly separated from model inferences.
2. **Specialization over monolithic prompts:** Each of the 7 agents owns a well-defined contract, prompt, and validation schema.
3. **Deterministic math over fabricated estimates:** TAM/SAM/SOM sizing and conflict detection execute in Python, never via unconstrained LLM arithmetic.
4. **Graceful degradation:** Partial agent outputs, provider failovers, structured-output repair, and Agent 07's deterministic local fallback ensure founders still receive transparent, actionable output under provider turbulence.
5. **Executive clarity:** Progressive disclosure, readable publisher-domain citations, and print-ready PDF exports turn complex multi-agent telemetry into an investor- and founder-friendly brief.

---

## Roadmap

| Component                                                      | Status      |
| -------------------------------------------------------------- | ----------- |
| Agent 01 — Startup Idea Research (`Concept Brief`)             | Implemented |
| Agent 02 — Market Analysis & Deterministic TAM/SAM/SOM         | Implemented |
| Agent 03 — Competitor Discovery & Grounding                    | Implemented |
| Agent 04 — SWOT, Risk Registers & 3×3 Risk Matrix              | Implemented |
| Agent 05 — MVP Roadmap & 4-Tier Prioritization                 | Implemented |
| Agent 06 — Go-To-Market & Pricing Analysis                     | Implemented |
| Two-Phase LangGraph Orchestration & Canonical Evidence Library | Implemented |
| Pre-Flight Input Validation & Flexible Geography Support       | Implemented |
| Gemini → Groq Fallback, Retry & Structured-Output Repair       | Implemented |
| Agent 07 — Dual-Mode AI Startup Advisor (Voice + Text)         | Implemented |
| Executive SaaS Frontend & Slide-Over Evidence Drawer           | Implemented |
| Executive PDF Report Generator (9-Section Print Export)        | Implemented |
| Historical Multi-Idea Comparison Dashboard                     | Planned     |
| Cloud-Hosted STT/TTS Voice Backend Integration                 | Planned     |

---

## Limitations

PitchCheck.ai provides AI-assisted startup research and decision support—not guaranteed commercial outcomes.

- Web research coverage depends on publicly indexed sources returned by the search provider.
- Indicative market-size estimates rely on retrieved secondary/industry reports and should be independently audited before financial modeling.
- Browser-native voice recognition (`SpeechRecognition`) depends on browser support (best experienced in Chrome/Edge) and microphone permissions; Text Mode is always available as a fallback.

---

## Contributing & License

Contributions, bug reports, and feature suggestions are welcome via pull requests. Please ensure `python -m ruff check .` and `python -m pytest -m "not live"` pass before submitting, and never commit `.env` files or API keys.

Distributed under the license specified in [LICENSE](LICENSE).

---

<p align="center">
  <strong>PitchCheck.ai</strong> — Built during the <strong>Infosys Springboard Virtual Internship 0.7</strong>
  <br>
  From startup ideas to evidence-backed opportunities.
</p>
