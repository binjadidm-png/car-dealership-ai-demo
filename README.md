# Car Dealership AI Demo

[![Launch Live Demo](https://img.shields.io/badge/Launch-Live%20Demo-2ea44f?style=for-the-badge&logo=github&logoColor=white)](https://binjadidm-png.github.io/car-dealership-ai-demo/)

A small Python demonstration of AI-oriented components for a car dealership workflow. It includes message validation, Arabic text normalisation, policy retrieval examples, search evaluation helpers, and a citation-verification guardrail.

## What is included

- **Interactive assistant chat:** ask questions in Arabic or English about the sample refund policies and complaint form. Rule-based answers show policy references when available; no API key is needed.
- **Structured message validation:** a `DealerMessage` Pydantic model validates route, date, complaint type, and refund request fields.
- **Arabic text normalisation:** converts Arabic-Indic digits to Western digits and normalises common Arabic letter variants.
- **Policy retrieval demo:** BM25 keyword search, a simple token-overlap search placeholder, and a hybrid score-combination example over three sample refund-policy chunks.
- **Evaluation helpers:** calculates Hit@1, Hit@5, and MRR for supplied question/reference pairs.
- **Citation checks:** checks whether a citation exists, is active, and contains the expected supporting text.

> **Scope note:** This is a demonstration, not a production RAG system. The vector-search method is a mock token-overlap implementation (it does not create embeddings), and the policy chunks are sample data. Do not use the sample policy as real dealership policy.

## Requirements

- Python 3.10 or newer
- Internet access on the first run to download the tokenizer for `Qwen/Qwen3-0.6B`

## Installation

Clone the repository and enter the project folder:

```bash
git clone https://github.com/binjadidm-png/car-dealership-ai-demo.git
cd car-dealership-ai-demo
```

Create and activate a virtual environment (recommended):

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the demo

```bash
python car_dealership_demo.py
```

The script initialises the tokenizer and runs sample message validation, keyword retrieval, and citation verification. The tokenizer may be downloaded from Hugging Face the first time it runs.

## Interactive HTML demo

Open `index.html` in a browser, or visit the hosted page once GitHub Pages is enabled. Start by typing a question into the assistant chat (for example, `كم مدة طلب الاسترداد؟` or `What is the refund deadline?`). The page also provides interactive examples for complaint validation, Arabic normalisation, sample policy search, and citation checks. The chat uses local rules, not a generative language model. It runs as a browser-only demonstration and is not connected to the Python script or a live AI model.

## Main files

- `index.html` — interactive browser demo.
- `car_dealership_demo.py` — Python demo implementation.

## Notes

- The current sample query and policy text are in English; Arabic normalisation is provided as a helper function.
- `evaluate_search()` is a utility function and needs a question set with expected source references before it can produce meaningful evaluation scores.
- This repository is intended for learning and demonstration. Review and adapt the validation rules, retrieval logic, policy data, and error handling before any real deployment.
