# Evidence — Day 22 Lab

## Task 1 — LangSmith RAG Pipeline
- `01_langsmith_traces.png` — Screenshot of LangSmith UI showing ≥ 50 traces

## Task 2 — Prompt Hub & A/B Routing
- `02_prompt_hub.png` — Screenshot of LangSmith Prompt Hub showing 2 prompt versions
- `02_ab_routing_log.txt` — Console log of 50 queries with v1/v2 routing labels

## Task 3 — RAGAS Evaluation
- `03_ragas_scores.png` — Screenshot of terminal showing V1 vs V2 comparison table
- `03_ragas_report.json` — JSON report with V1 and V2 scores

## Task 4 — Guardrails Validators
- `04_pii_demo_log.txt` — Console output of PII detection test cases
- `04_json_demo_log.txt` — Console output of JSON repair test cases

---

## Analysis: V1 vs V2 Prompt Performance

Based on RAGAS evaluation results:

**Prompt V1 (Concise):**
- Faithfulness: 0.9560 ⭐
- Answer Relevancy: 0.8969
- Context Recall: 0.9800
- Context Precision: 0.9830

**Prompt V2 (Structured):**
- Faithfulness: 0.8488
- Answer Relevancy: 0.8763
- Context Recall: 0.9800
- Context Precision: 0.9833

**Winner: V1**

V1 achieves significantly higher faithfulness (0.956 vs 0.849), meaning its answers are more factually grounded in the retrieved context. V1's concise instruction style appears to reduce hallucination compared to V2's more elaborate structured format. Both prompts achieve excellent context recall and precision (>0.98), indicating the retrieval quality is consistent regardless of prompt choice.

**Recommendation:** Use V1 for production due to superior faithfulness while maintaining comparable relevancy.
