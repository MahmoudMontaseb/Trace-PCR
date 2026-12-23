# TRACE-pCR Intake

Agentic intake pipeline and web dashboard for harmonizing NCBI GEO Series Matrix cohorts (`GSE*`) ahead of downstream pCR audit workflows.

TRACE-pCR Intake validates sample identities, inspects study metadata through a private read-only **FastMCP** server (Streamable HTTP), proposes clinical field mappings via the **OpenAI Agents SDK**, enforces deterministic Python guardrails, and exports SHA-256-verified handoff packages (`experiment_manifest.json` and `audit.json`). It never authorizes model training, approves experiments, or guesses undocumented clinical codes.

---

## Architecture

```text
Web Dashboard / CLI ──▶ Planning Guide ──▶ Operator Approval ──▶ Intake Agent ──▶ Python Validation ──▶ Handoff Package
                              │                                       │                                        │
                              └──────── Read-Only FastMCP HTTP ───────┘                                   Study Guide
                                          │                 │
                                    Bound Matrix     Reviewed Profiles
                                               (Exact / Lexical / CPU MiniLM)
```

- **Multi-role agentic orchestration (OpenAI Agents SDK):**
  - **Planning Guide** (`tracepcr/study_chat.py`) — inspects selected cohorts and explains preprocessing steps before execution.
  - **Intake Agent** (`tracepcr/agent.py`) — investigates fields and literal codes across multi-step tool calls, records clarification questions, and proposes verified links.
  - **Study Guide** (`tracepcr/study_chat.py`) — answers post-export questions with bounded live table previews, counts, and session memory.
- **Read-only MCP tool layer (`tracepcr/mcp_server.py`):** Per-session localhost Streamable HTTP server protected by a random `x-intake-token` header, exposing `inspect_input`, `study_metadata`, and `lookup_evidence`.
- **Hybrid review-only retrieval (`tracepcr/semantic_retrieval.py`, `tracepcr/discovery.py`):** Exact match → lexical similarity (`>= 0.88`) → optional local CPU ONNX embeddings (`all-MiniLM-L6-v2`, cosine `>= 0.65`). Suggestions always require human review.
- **Deterministic Python guardrails (`tracepcr/geo.py`, `tracepcr/pipeline.py`, `tracepcr/intake_service.py`):** Blocks invalid files before LLM calls, gates `submit_mapping` behind evidence checks, rejects unreviewed proposals, leaves undocumented codes blank (`None`), checks `SHA-256` digests and GSM ordering, and supports checkpointed resume.

---

## Quick Start

Requires **Python 3.11+**.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables (optional — leave empty for offline Simulation)
cp .env.example .env

# 4. Launch the dashboard
python run.py
```

The dashboard starts at `http://127.0.0.1:8765/` and opens automatically in your browser.

---

## Configuration & Providers

Store keys in `.env` (git-ignored) or export them in your shell:

| Variable | Description |
| --- | --- |
| `GROQ_API_KEY` | Groq API key (`live`, `cloud`, `auto` modes) |
| `GROQ_MODEL` | Optional Groq model override (default: `openai/gpt-oss-20b`) |
| `GEMINI_API_KEY` | Google Gemini API key (`gemini` and `cloud` fallback; uses `gemini-3.1-flash-lite`) |
| `TRACE_EMBEDDINGS_ENABLED` | Enable optional CPU semantic retrieval (`true` by default via `run.py`; set `false` for lexical-only) |
| `TRACE_EMBEDDINGS_MIN` | Cosine similarity threshold for semantic suggestions (default: `0.65`) |
| `TRACE_RETRIEVAL_LIMIT` | Maximum candidates returned per lookup (default: `3`) |

### Supported Dashboard Modes

| Mode | Behavior |
| --- | --- |
| **Groq → Gemini** (`cloud`) | Starts with Groq and automatically falls back to Gemini on rate limits or transient `5xx` errors. |
| **Groq only** (`live`) | Direct Groq execution via the OpenAI Agents SDK. |
| **Gemini** (`gemini`) | Direct Gemini execution via the OpenAI-compatible endpoint. |
| **Simulation** (`demo`) | Keyless offline mode using mocked model replies with the real SDK, MCP server, and Python validation. |
| **Auto / Local Qwen** *(optional)* | Connects to a local OpenAI-compatible server at `http://127.0.0.1:18981/v1` (`TRACE_LOCAL_MODEL`, default `qwen2.5-3b`). |

---

## Datasets & Optional CPU Embeddings

- **Registered cohorts (`data/`):** Four public NCBI GEO breast cancer matrices (`GSE20194`, `GSE20271`, `GSE32646`, `GSE41998`) with reviewed profiles under `tracepcr/profiles/`. You can also fetch any registered cohort via `python -m tracepcr download <GSE_ID> <path>`, upload a synthetic fixture such as `examples/inputs/fifth.txt`, or paste a GEO accession in the dashboard.
- **Optional MiniLM CPU embeddings:** Exact and lexical matching work out of the box. To enable local ONNX cosine retrieval (`sentence-transformers/all-MiniLM-L6-v2`, Apache-2.0):

```bash
pip install -r requirements-embeddings.txt
python -m tracepcr.semantic_retrieval
```

This downloads `model.onnx` and `tokenizer.json` to `models/minilm/` and verifies both SHA-256 checksums.

---

## CLI & Handoff Verification

All core workflows are also accessible from the CLI:

```bash
python -m tracepcr inspect examples/inputs/fifth.txt
python -m tracepcr mcp-check examples/inputs/fifth.txt
python -m tracepcr simulate examples/inputs/fifth.txt --out runs/sim_fifth
python -m tracepcr agent examples/inputs/fifth.txt --out runs/agent_fifth --provider cloud
python -m tracepcr preprocess data --out runs/cohort_build --simulate
```

Verify any extracted handoff package against its `experiment_manifest.json` SHA-256 digests:

```bash
python verify_handoff.py path/to/extracted_package
```

---

## Testing

```bash
python -m unittest discover -s tests -v
node --check tracepcr/web/app.js
```

---

## Project Structure

```text
.
├── run.py                       # Local dashboard entry point (http://127.0.0.1:8765/)
├── verify_handoff.py            # Exported package SHA-256 & manifest verifier
├── evaluate_retrieval.py        # Offline retrieval benchmark (exact / lexical / semantic / hybrid)
├── evaluate_unseen.py           # Unseen GEO study inspection benchmark
├── requirements.txt             # Core runtime dependencies
├── requirements-embeddings.txt  # Optional ONNX CPU embeddings dependencies
├── .env.example                 # Environment variable template
├── .github/workflows/           # CI workflow (tests + JS syntax verification)
├── data/                        # Public GEO Series Matrix cohorts (GSE*)
├── examples/                    # Synthetic test inputs and sample audits
├── tests/                       # Unit and integration test suite
└── tracepcr/
    ├── agent.py                 # Intake Agent (OpenAI Agents SDK), ModelRouter, RecordedMCP
    ├── mcp_server.py            # Read-only FastMCP Streamable HTTP server
    ├── study_chat.py            # Planning Guide & Study Guide agents + bounded export queries
    ├── pipeline.py              # Deterministic inspection, mapping validation, and exports
    ├── preprocessing.py         # Multi-cohort QC exclusions and inverse-normal rank transform
    ├── semantic_retrieval.py    # Hybrid exact / lexical / ONNX MiniLM retrieval
    ├── discovery.py             # Unseen study relevance assessment and concept discovery
    ├── catalog.py               # Reviewed JSON study profile loader and validator
    ├── geo.py / geo_soft.py     # Streaming GEO Series Matrix parser and SOFT reassembler
    ├── handoff.py               # Pydantic IntakeManifest handoff contract
    ├── intake_service.py        # Immutable fingerprint verification and cohort checkpoints
    ├── dashboard.py             # Starlette web backend and REST API
    ├── demo.py                  # Offline simulation client (real SDK + MCP)
    ├── review.py                # Human codebook review CLI
    ├── profiles/                # Reviewed study profiles (JSON) and frozen probe list
    └── web/                     # Local web UI assets
```

## Attribution

The local web UI bundles the Manrope font under its [SIL Open Font License](tracepcr/web/manrope-license.txt).
