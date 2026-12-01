# Báo cáo cuối cùng — Day 17 Track 3

## Trạng thái yêu cầu

| Phần | Trạng thái | Bằng chứng |
|---|---|---|
| Part 1–3 | PASS | Khám phá corpus, chunking/BM25/RRF và agentic workflow đã triển khai; `pytest -q` có 20 passed. |
| Part 4 — page notes và dedup | PASS | 110/110 page notes thành công, 16 cặp near-duplicate. |
| Part 4 — compiled wiki | PASS | Có 22 topic files, index và lint; hai bài `frameworks` và `time` đã được compile lại với citation hợp lệ. |
| Part 5 — knowledge graph | PASS | 110 pages, 733 nodes, 2,342 edges, 270 LLM edges, 110 checkpoint. |
| Part 6 — GraphRAG/hybrid | PASS | Cả GraphRAG và hybrid đã chạy trong benchmark đầy đủ. |
| Part 7 — benchmark | PASS | 150 latest rows = 6 systems × 25 questions, zero latest errors, có `out/benchmark.md`. |

## Kết quả thực tế

- Wiki: 110/110 notes, 22 topic files, 16 duplicate pairs, 3 conflict lines.
- Graph: 110 pages, 733 nodes, 2,342 edges, 270 LLM edges.
- Index cost ghi nhận: Wiki $0.1628 (46 calls, 77,872 input / 63,317 output tokens); Graph $0.0568 (111 calls, 111,761 input / 14,442 output tokens).
- Benchmark: Graph 34%; Flat 30%; Hybrid 30%; Agentic 26%; Wiki 24%; Closed-book 12%.
- Artifact chính: `out/benchmark.md`, `out/index_costs.json`, `out/bench_results.jsonl`, `out/graph.json`, `out/graph.graphml`, `out/triples.jsonl`, `data/wiki/index.md`.

## Xử lý Wiki completion

`frameworks` có 43 trang/341 facts và `time` có 9 trang/82 facts. Nguyên nhân ban đầu là `finish_reason=length` và `message.content` rỗng tại budget 1,600. Lệnh scoped cho đúng hai topic dùng budget 4,096, `reasoning_effort="minimal"`, `verbosity="low"` và `require_complete`; cả hai trả nội dung đầy đủ, không bị cắt, và chỉ được ghi sau khi qua empty-response guard. Không đổi model/provider, không tạo facts giả, không chạy lại 20 topic thành công.

## Sửa chữa đã thực hiện

- Graph có checkpoint/resume theo trang và accounting chi phí cộng dồn.
- Judge timeout của benchmark trở thành lỗi retryable, không làm sập toàn bộ benchmark; `--rerun` chỉ thay kết quả system được chọn.
- Wiki chỉ retry theo topic, ghi atomically, và từ chối article rỗng.

## Kiểm tra cuối

`/Users/truongloivi/Documents/AI20K26/.venv/bin/python scripts/verify_phase2.py`, `pytest -q`, `py_compile`, và `git diff --check` đều pass; pytest: **20 passed**. Không chạy lại page-note enrichment, Graph build, full Wiki build hay benchmark trong đợt kiểm tra cuối.

## Kết luận nộp bài

Repository đã có các artifact bắt buộc và có thể commit. Trước khi nộp, người học cần điền danh tính và hoàn tất kiểm tra tay 5 quyết định judge/break-even trong `REPORT.md`.
