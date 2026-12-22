# =====================================================================
# Car Dealership AI System Demo - Complete Project Code
# =====================================================================

import os
import re
import json
import time
import datetime as dt
import pandas as pd
from typing import Literal
from pydantic import BaseModel, Field, ValidationError
from transformers import AutoTokenizer
from rank_bm25 import BM25Okapi

# ---------------------------------------------------------------------
# 1. Project Settings & Constants
# ---------------------------------------------------------------------
PROJECT_NAME = "car dealership"
MODEL_NAME = "Qwen/Qwen3-0.6B"
CHAR_LIMIT = 100

print(f"Initializing {PROJECT_NAME} AI system...")

# ---------------------------------------------------------------------
# 2. Tokenization & Token Counting Setup
# ---------------------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def count_tokens(text):
    return len(tokenizer.encode(text, add_special_tokens=False))

# ---------------------------------------------------------------------
# 3. Message Schemas & Pydantic Validation (Data Guardrails)
# ---------------------------------------------------------------------
complaint_types = (
    "damage", "broken", "overcharge",
    "lost_item", "accessibility", "staff",
    "cleanliness", "other", "technical_issue"
)

class DealerMessage(BaseModel):
    route: str | None = Field(default=None, pattern=r"[A-Za-z0-9٠-٩ء-ي\\s]+")
    date: dt.date | None = None
    complaint_type: Literal[complaint_types]
    refund_requested: bool

# ---------------------------------------------------------------------
# 4. Arabic Text Normalisation Helper
# ---------------------------------------------------------------------
def normalise_arabic(text):
    text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    text = re.sub(r"[\\u064B-\\u0652\\u0640]", "", text)
    text = re.sub("[أإآ]", "ا", text)
    text = text.replace("ة", "ه").replace("ى", "ي")
    return text.lower()

# ---------------------------------------------------------------------
# 5. Policies (CHUNKS) Definition & Mock Search System
# ---------------------------------------------------------------------
chunks = [
    {
        "ref": "P03.1",
        "page": "P03",
        "lang": "en",
        "status": "in force",
        "text": "Refund Policy. Eligibility. Refunds are available for damage cars."
    },
    {
        "ref": "P03.2",
        "page": "P03",
        "lang": "en",
        "status": "in force",
        "text": "Refund Policy. Claim Period. Claims must be submitted within 14 days."
    },
    {
        "ref": "P03.3",
        "page": "P03",
        "lang": "en",
        "status": "in force",
        "text": "Refund Policy. Refund Method. Refunds are returned to the original payment method."
    }
]

class SearchEngine:
    def __init__(self, document_chunks):
        self.chunks = document_chunks
        # Prepare BM25
        tokenized_corpus = [c["text"].lower().split() for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def keyword_search(self, question, k=5):
        scores = self.bm25.get_scores(question.lower().split())
        top_indices = sorted(range(len(self.chunks)), key=lambda i: -scores[i])[:k]
        return [(scores[i], self.chunks[i]) for i in top_indices]

    def vector_search(self, question, k=5):
        # Mock vector search based on token intersections
        q_words = set(question.lower().split())
        scored_chunks = []
        for c in self.chunks:
            c_words = set(c["text"].lower().split())
            intersection = len(q_words.intersection(c_words))
            scored_chunks.append((float(intersection), c))
        scored_chunks.sort(key=lambda x: -x[0])
        return scored_chunks[:k]

    def hybrid_search(self, question, k=5):
        # Reciprocal Rank Fusion (RRF) simulation
        kw_results = self.keyword_search(question, k=10)
        v_results = self.vector_search(question, k=10)

        ranks = {}
        for score, chunk in kw_results:
            ref = chunk["ref"]
            ranks[ref] = ranks.get(ref, 0) + 1.0 / (score + 1.0)
        for score, chunk in v_results:
            ref = chunk["ref"]
            ranks[ref] = ranks.get(ref, 0) + 1.0 / (score + 1.0)

        chunk_map = {c["ref"]: c for c in self.chunks}
        sorted_refs = sorted(ranks.items(), key=lambda x: -x[1])[:k]
        return [(score, chunk_map[ref]) for ref, score in sorted_refs]

search_engine = SearchEngine(chunks)

# ---------------------------------------------------------------------
# 6. Evaluation Logic
# ---------------------------------------------------------------------
def evaluate_search(search_func, questions):
    hit_1 = hit_5 = mrr = 0
    for q in questions:
        results = search_func(q["question"], 5)
        refs = [chunk["ref"] for _, chunk in results]
        source = q["source"]
        hit_1 += source in refs[:1]
        hit_5 += source in refs
        mrr += 1 / (refs.index(source) + 1) if source in refs else 0

    n = len(questions)
    return {
        "Hit@1": round(hit_1 / n, 2),
        "Hit@5": round(hit_5 / n, 2),
        "MRR": round(mrr / n, 2)
    }

# ---------------------------------------------------------------------
# 7. Citations & Verification Guardrail
# ---------------------------------------------------------------------
def verify_citation(answer, expected_text, documents, active_refs):
    ref = answer.split("[")[1].split("]")[0] if "[" in answer else ""
    checks = {
        "Cited": bool(ref),
        "Exists": ref in documents,
        "In Force": ref in active_refs,
        "Supports": expected_text in answer and expected_text in documents.get(ref, "")
    }
    return checks, "Accepted" if all(checks.values()) else "Rejected"

# ---------------------------------------------------------------------
# 8. Main Demo Execution Run
# ---------------------------------------------------------------------
if __name__ == "__main__":
    print("\n--- Running Core Demos ---")

    # Demo 1: Pydantic Validation
    print("\n[Demo 1] Validating Incoming Message Schema:")
    sample_message = {
        "route": "king fahad rood",
        "date": "2026-10-30",
        "complaint_type": "damage",
        "refund_requested": True
    }
    try:
        validated = DealerMessage.model_validate(sample_message)
        print("✅ Schema Validation Success:")
        print(validated.model_dump_json(indent=2))
    except ValidationError as e:
        print("❌ Validation Failed:", e.json())

    # Demo 2: Keyword and Hybrid Search
    print("\n[Demo 2] Retrieval & Search Performance:")
    query = "How many days to claim a damage refund?"
    print(f"Searching Policy for: '{query}'")
    for score, chunk in search_engine.keyword_search(query, k=2):
         print(f"-> Found chunk {chunk['ref']} (Score: {score:.2f}): {chunk['text']}")

    # Demo 3: Citation Quality Checker
    print("\n[Demo 3] Policy Citation and Fact Verification:")
    policy_database = {
        "P03.2": "Claims must be submitted within 14 days."
    }
    simulated_answer = "Your claim must be submitted within 14 days. [P03.2]"
    checks, decision = verify_citation(
        answer=simulated_answer,
        expected_text="14 days",
        documents=policy_database,
        active_refs=["P03.2"]
    )
    print(f"AI Reply: {simulated_answer}")
    print(f"Verification Decision: {decision}")
    for check_name, passed in checks.items():
         print(f" - {check_name}: {'pass ✅' if passed else 'fail ❌'}")

    print("\n--- Demo Completed Successfully! ---")
