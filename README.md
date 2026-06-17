# STEPS-MATA Official Release

Reference implementation of **STEPS-MATA** from the paper:

Official implementation of *STEPS-MATA: A Temporal Web Knowledge System for Adaptive Stock Prediction*.


- **STEPS** — Semantic-Temporal Evidence Path Sampling (`--model_name steps`)
- **MATA** — Multi-Aspect Temporal Adaptation (`--style mata` + `classify_rolling_heads.py`)
- Data: will be released upon acceptance (see Section 4.1)
---

## Experiment Mapping

| Paper setting | CLI |
|---------------|-----|
| Web Search baseline | `exp_nograph.py --model_name GCS --style direct` |
| Semantic Retrieval baseline | `exp_nograph.py --model_name RAG --style direct` |
| STEPS retrieval | `exp_graph.py` / `exp_graph_UAE.py --model_name steps` |
| MATA multi-aspect reasoning | `--style mata` |
| MATA test-time adaptation | `classify_rolling_heads.py --lookback_days 20` |

---

## Repository Layout

```
official_src/
├── config/paths.json          # Project-relative paths (models, data, outputs)
├── models/
│   ├── steps_RAG.py           # STEPS + MATA agents
│   ├── Graph_RAG.py
│   ├── noGraph_RAG.py         # Baseline retrieval
│   └── FinGPT.py
├── scripts/
│   ├── exp_graph.py           # CSI-100 / BGE-ZH
│   ├── exp_graph_UAE.py       # NDX-100 / UAE-Large-V1
│   ├── exp_nograph.py         # Web Search & Semantic Retrieval
│   ├── classify_rolling_heads.py
│   ├── mata_features.py
│   ├── direct_inference.py
│   ├── chinese_embedding.py   # BGE-Large-ZH-v1.5
│   ├── UAE_embedding.py       # UAE-Large-V1 (English)
│   ├── paths_config.py
│   └── utils.py / vllm_client.py / summary_agent.py
└── bash/                      # vLLM server launch scripts only
    ├── vllm_server_llama3-8b.bash
    ├── vllm_server_llama3-70b.bash
    ├── vllm_server_qwen3-8b.bash
    ├── vllm_server_qwen3-32b.bash
    └── vllm_server_fino1-14b.bash
```

---

## Path Configuration

Paths are defined in `config/paths.json` and resolved relative to the `official_src/` root. Override via environment variables:

| Variable | Purpose |
|----------|---------|
| `HF_HOME` / `HF_CACHE` | Hugging Face cache root |
| `DATA_DIR` | Data directory |
| `OUTPUT_DIR` | Output directory |
| `MODEL_PATH_<KEY>` | Per-model path (e.g. `MODEL_PATH_LLAMA3_8B_INSTRUCT`) |
| `UAE_MODEL_PATH` | UAE encoder directory |
| `VLLM_MODEL` | Model path in vLLM launch scripts |

Default model cache: `cache/huggingface/` (download weights yourself).

---

## Data

### Expected Layout

Place data under `data/` (or set `DATA_DIR`):

```
data/
├── index_csi100.csv              # CSI-100 constituents
├── index_nasdaq.csv              # NASDAQ-100 constituents
├── csi100_ts.pkl                 # CSI-100 daily prices & labels
├── ndx100_ts.pkl                 # NASDAQ-100 daily prices & labels
├── csi100_business_summary.pkl   # Company summaries (for prompts)
├── ndx100_business_summary.pkl
├── csi100_static_knowledge.pkl   # Industry meta-KG (Shenwan + embeddings)
├── ndx100_static_knowledge.pkl   # Industry meta-KG (GICS + embeddings)
└── news_llama3/
    ├── csi100_summary.pkl        # Chinese news pool (BGE embeddings)
    └── ndx100_summary_UAE.pkl    # English news pool (UAE embeddings)
```

`output/` and `logs/` are created by experiment scripts.

> **This repository contains code only — no experimental data.**  
> **The full dataset will be released upon paper acceptance** (see paper Section 4.1).

### Markets & Evaluation Window

| Item | Description |
|------|-------------|
| Markets | NASDAQ-100 (English), CSI-100 (Chinese) |
| Evaluation period | 2024-01-01 — 2025-12-31 (trading calendar via `utils.get_trading_days`) |
| Target | Next-day return binned into 12 labels: `D5+` … `D1`, `U1` … `U5+` (paper Section 3) |
| Leakage control | For trading day \(t\), only information published **strictly before \(t\)** is used |

### Required Fields

**Index files** (`index_csi100.csv` / `index_nasdaq.csv`)

- Column: `symbol` (6-digit string for CSI, ticker for NDX)
- Defines the cross-sectional stock set per trading day

**Price & labels** (`csi100_ts.pkl` / `ndx100_ts.pkl`)

- Columns (case-normalized by scripts): `Date`, `Symbol`, `daily_return`, `daily_return_bins`
- `daily_return_bins` uses the 12 label strings above
- Used by `classify_rolling_heads.py` and `direct_inference.py` for `ground_truth`

**Company summaries** (`*_business_summary.pkl`)

- Indexed by `(level, symbol)` with a `Summary` field for LLM prompts

**Static knowledge graphs** (`*_static_knowledge.pkl`)

- Industry meta-knowledge edges (company–industry, industry–sector, etc.)
- Columns include `Subject`, `Object`, `embedding`
- Merged with dynamic news edges for STEPS graph walks (`steps_RAG.py`)

**News pools** (`news_llama3/*.pkl`)

Each row is one article. Core columns:

| Column | Description |
|--------|-------------|
| `published time` | `YYYY-MM-DD` |
| `symbol` | Linked stock code |
| `url` | Document ID (for retrieval alignment) |
| `one_sentence` | LLM summary (embedding input) |
| `embedding` | Precomputed vector (BGE-ZH for CSI, UAE for NDX) |
| `refined_entities` | Entity list (for graph construction) |
| `refined_entities_len` | Entity count (STEPS filters rows with `< 6`) |

Precompute embeddings with `chinese_embedding.py` / `UAE_embedding.py`.

### Data Pipeline (from code)

1. Raw news → `summary_agent.py` (summary + entity extraction)  
2. Embeddings → `chinese_embedding.py` (ZH) / `UAE_embedding.py` (EN)  
3. Meta-knowledge → GICS (NDX) / Shenwan (CSI) per paper Section 4.1  
4. Price labels → compute `daily_return` and 12-bin `daily_return_bins`

### Preloaded Retrieval (optional)

Pass `--preload_doc_path` with a CSV (`symbol`, `date`, `retrieved files`) to skip online FAISS / graph walks during LLM inference.

### Model Weights (required to run)

We use Hugging Face pre-trained encoders and LLMs. Download to `cache/huggingface/` (see `config/paths.json`) or override via `HF_HOME` / `MODEL_PATH_*`.

---

## Prompt Templates

All LLM prompt stages used in this codebase:

| Stage | Purpose | Module | Experiment |
|-------|---------|--------|------------|
| P1 | News summary + entity extraction | `summary_agent.py` | KG construction (Section 4.1) |
| P2 | Retrieval query text | `noGraph_RAG.default_query` | STEPS / RAG semantic search |
| P3 | Retrieved evidence block | `utils.generate_prompt_ll3` | All LLM inference runs |
| P4 | Direct 12-bin prediction | `noGraph_RAG.initialize_message` | Baselines (`style=direct`) |
| P5 | Single-aspect MATA agent | `steps_RAG._build_single_question_messages` | STEPS-MATA (`style=mata`, ×9) |
| P6 | FinGPT template | `FinGPT.SYSTEM_PROMPT` + `generate_prompt_fingpt` | FinGPT baseline |

Full prompt strings live in the source files above. Summary:

**P1 (summary_agent)** — EN system: summarize news and list ≥2 unique noun entities under `Key Entities:`. ZH system: 中文总结并在「关键实体」下列出至少两个名词实体.

**P2 (default_query)** — Short query embedding text with company summary and target date (ZH/EN).

**P3 (generate_prompt_ll3)** — Wraps retrieved docs as `<date>…</date><doc>…</doc>` under `<Target Company>` / `<目标公司>` headers; user message prefixes `<Company Summary>…</Company Summary>`.

**P4 (direct baseline)** — Two system messages: (1) nine financial perspectives; (2) 12-bin label definitions; output first line as `$$U3$$`-style bin between `$$` delimiters.

**P5 (MATA)** — Nine parallel calls, one per aspect (market share, company strategies, products performance, industry status, investor sentiment, stock risk, competitor status, supplier status, innovation sustainability). Each returns:

```
Perspective: {title}
Signal: <positive|neutral|negative>
Confidence: <0-1>
Evidence: ...
Rationale: ...
```

Aggregated as `[Q1] … [Q9]` blocks for `mata_features.py`.

**P6 (FinGPT)** — Llama2-chat `[INST] <<SYS>>…<</SYS>>` with nine-aspect + 12-bin system; user: `STOCK: …; DATE: …; NEWS: …`.

### Output Conventions

| Setting | LLM output | Downstream |
|---------|------------|------------|
| Baseline `direct` | First-line bin inside `$$…$$` | `direct_inference.py` |
| MATA `mata` | 9× `Signal: positive\|neutral\|negative` | `mata_features.py` → `classify_rolling_heads.py` |
| KG build | Summary + `Key Entities:` / `关键实体` | `summary_agent.py` → news pool |

---

## Quick Start

```bash
cd official_src
pip install -r requirements.txt

# 1) Start vLLM (example: Llama3-8B)
bash bash/vllm_server_llama3-8b.bash 0,1

# 2) STEPS-MATA signal generation (CSI-100)
cd scripts
python exp_graph.py \
  --model_name steps --style mata \
  --backbone vllm --language zh \
  --result_path ../output/csi100_steps_mata.csv

# 3) Baseline: Semantic Retrieval
python exp_nograph.py \
  --model_name RAG --style direct \
  --backbone vllm --language zh

# 4) MATA adaptation head
python classify_rolling_heads.py \
  --input_csv ../output/csi100_steps_mata.csv \
  --lookback_days 20 \
  --output_csv ../output/csi100_steps_mata_hgb.csv

# 5) Precompute embeddings (optional)
python chinese_embedding.py \
  --doc_path ../data/news_llama3/csi100_summary.pkl \
  --result_path ../data/news_llama3/csi100_summary_embedded.pkl
python UAE_embedding.py \
  --doc_path ../data/news_llama3/ndx100_summary.pkl \
  --result_path ../data/news_llama3/ndx100_summary_UAE.pkl
```

---

**Last updated**: 2026-06-17 · Code-only release (double-blind review; no data included)
