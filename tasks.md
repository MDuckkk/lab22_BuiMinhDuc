# Tasks — Day 22: LangSmith + Prompt Versioning

## Task 1 — LangSmith RAG Pipeline
File: `01_langsmith_rag_pipeline.py`

- [ ] Load `.env` và set các biến môi trường LangSmith (`LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT`)
- [ ] Tạo `ChatOpenAI` và `OpenAIEmbeddings` trỏ đến endpoint của bạn
- [ ] Implement `build_vectorstore()`: đọc dataset, split chunks (size=500, overlap=50), index bằng FAISS
- [ ] Implement `build_rag_chain()`: tạo retriever (k=3), build LCEL chain (retriever → prompt → LLM → parser)
- [ ] Thêm `@traceable` decorator vào hàm `ask()`
- [ ] Implement `main()`: chạy 50 câu hỏi, in kết quả, xác nhận traces đã gửi

Output mong đợi: ≥ 50 traces xuất hiện trên LangSmith UI

---

## Task 2 — Prompt Hub & A/B Routing
File: `02_prompt_hub_ab_routing.py`

- [ ] Viết `PROMPT_V1`: ngắn gọn, trả lời 2-4 câu
- [ ] Viết `PROMPT_V2`: có cấu trúc, trả lời 3-5 câu theo dạng hướng dẫn
- [ ] Implement `push_prompts_to_hub()`: push cả 2 prompt lên LangSmith Prompt Hub
- [ ] Implement `pull_prompts_from_hub()`: pull về từ Hub, fallback về local nếu lỗi
- [ ] Implement `get_prompt_version()`: routing deterministic bằng `hash(request_id) % 2`
- [ ] Implement `ask_ab()`: chạy RAG với prompt được chọn, thêm `@traceable`
- [ ] Implement `main()`: chạy 50 câu qua router, log version mỗi câu, in tổng kết V1/V2

Output mong đợi: 2 prompt visible trên Prompt Hub + log routing 50 queries

---

## Task 3 — RAGAS Evaluation
File: `03_ragas_evaluation.py`

- [ ] Định nghĩa `PROMPT_V1` và `PROMPT_V2` (copy từ task 2)
- [ ] Implement `build_vectorstore()` (copy từ task 1)
- [ ] Implement `run_rag()`: trả về `{"answer": str, "contexts": list[str]}` — contexts phải là list, không join
- [ ] Implement `collect_rag_outputs()`: chạy 50 QA pairs qua 1 prompt version
- [ ] Implement `build_ragas_dataset()`: tạo `EvaluationDataset` từ `SingleTurnSample`
- [ ] Implement `run_ragas_eval()`: chạy `evaluate()` với 4 metrics, tính mean score bằng numpy
- [ ] Implement `main()`: chạy cả V1 và V2, in bảng so sánh, lưu `data/ragas_report.json`

Output mong đợi: faithfulness ≥ 0.8 cho ít nhất 1 version + file JSON được lưu

> ⏰ Task này mất ~20-30 phút. Chạy sớm!

---

## Task 4 — Guardrails Validators
File: `04_guardrails_validator.py`

- [ ] Import `Guard`, `Validator`, `register_validator`, `PassResult`, `FailResult`, `OnFailAction`
- [ ] Implement `PIIDetector`:
  - Thêm `@register_validator(name="pii-detector", data_type="string")`
  - Kế thừa `Validator`
  - Định nghĩa regex patterns cho EMAIL, PHONE, SSN, CREDIT_CARD
  - Implement `validate()`: tìm và redact PII, trả về `PassResult(value_override=redacted_text)`
- [ ] Implement `JSONFormatter`:
  - Thêm `@register_validator(name="json-formatter", data_type="string")`
  - Kế thừa `Validator`
  - Implement `_repair()`: strip markdown fences, fix single quotes, xóa trailing commas
  - Implement `validate()`: parse JSON → nếu lỗi thì repair → nếu vẫn lỗi trả `FailResult`
- [ ] Implement `demo_pii_guard()`: tạo Guard, test 6 cases (email, phone, SSN, credit card, multi-PII, clean)
- [ ] Implement `demo_json_guard()`: tạo Guard, test 5 cases (valid, fenced, single quotes, trailing comma, invalid)

Output mong đợi: PII bị redact, JSON được repair, invalid JSON trả lỗi rõ ràng

---

## Evidence cần thu thập

- [ ] `evidence/01_langsmith_traces.png` — screenshot LangSmith UI với ≥ 50 traces
- [ ] `evidence/02_prompt_hub.png` — screenshot Prompt Hub với 2 prompt versions
- [ ] `evidence/02_ab_routing_log.txt` — console log 50 queries với v1/v2 labels
- [ ] `evidence/03_ragas_scores.png` — screenshot bảng so sánh V1 vs V2
- [ ] `evidence/03_ragas_report.json` — copy của `data/ragas_report.json`
- [ ] `evidence/04_pii_demo_log.txt` — console output PII test cases
- [ ] `evidence/04_json_demo_log.txt` — console output JSON repair test cases

---

## Checklist nộp bài

- [ ] 4 file Python chạy không lỗi
- [ ] `data/ragas_report.json` tồn tại và có V1 + V2 scores
- [ ] Tất cả 7 evidence files có mặt
- [ ] Public GitHub repo URL
- [ ] LangSmith project URL (≥ 100 traces visible)
- [ ] Không commit `.env` hoặc API keys vào code
