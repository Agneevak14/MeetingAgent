# 📝 MeetingAgent — Lightweight AI Meeting Summarizer (No Bus Errors, No Heavy Dependencies)

MeetingAgent is a pair of ultra-lightweight, crash-proof Python scripts for converting raw meeting transcripts into structured summaries with:

- Key points
- Decisions made
- Action items with assigned owners and deadlines

Unlike many summarizers, these models:

- Use only tiny, reliable NLP models (DistilBERT Q&A + MiniLM embeddings + spaCy)
- Avoid bert-extractive-summarizer, preventing MacOS bus errors
- Work on Apple Silicon, Intel Mac, Linux, Windows, venv, Anaconda — anywhere

This repo contains two versions of the MeetingAgent:

1. **v1 – Rule-Based Classifier + Narrative Summary**
2. **v2 – Embedding-Based Extractive Summarizer + Precision Task Extraction (recommended)**

---

## 📂 Repository Structure

meeting-agent/
│
├── meeting_agent_v1.py    # Rule-based summarizer with narrative output
├── meeting_agent_v2.py    # Stable, embedding-based summarizer (recommended)
├── README.txt             # You are here
└── requirements.txt       # Pip dependencies

---

# 🚀 Features

### ✔️ Version 1: Rule-Based Meeting Agent

A classic, interpretable approach using:

- Keyword heuristics for Ideas, Concerns, Decisions, Actions
- spaCy NER to tag people and dates
- Auto-generated narrative report in natural language

Use this if you'd like readable, story-style output.

---

### ✔️ Version 2: Embedding-Based Meeting Agent (Recommended)

This version is faster, more stable, and more accurate:

- MiniLM sentence embeddings (sentence-transformers)
- Semantic centrality ranking → top key sentences
- DistilBERT Q&A → precise extraction of decisions
- spaCy NER → robust extraction of action items
- Zero risk of MacOS bus errors

Use this if you want a reliable, production-ready summarizer.

---

# ⚙️ Installation

pip install transformers sentence-transformers spacy torch
python -m spacy download en_core_web_sm

Avoid installing bert-extractive-summarizer → it often causes segmentation faults on MacOS.

---

# ▶️ Usage

Each script is self-contained. Just run:

python meeting_agent_v1.py
or
python meeting_agent_v2.py

To change the transcript, edit the block at the bottom:

transcript = """
John: We're behind on the dashboard project.
...
"""

---

# 🧠 How It Works

## Version 1 Logic

- Cleans transcript (removes timestamps & names)
- Splits into sentences
- Categorizes using heuristics:
  - ideas (suggest, propose, what if…)
  - concerns (risk, worried…)
  - decisions (agreed, decided…)
  - actions (will, prepare, finish, by…)
- Extracts owners + deadlines using spaCy NER
- Produces a human-like meeting summary

---

## Version 2 Logic

- Cleans transcript
- Embeds sentences using MiniLM
- Selects key sentences using semantic centrality
- Uses DistilBERT Q&A to extract decisions
- Uses keyword triggers + NER for action items
- Outputs structured, developer-friendly summaries

---



