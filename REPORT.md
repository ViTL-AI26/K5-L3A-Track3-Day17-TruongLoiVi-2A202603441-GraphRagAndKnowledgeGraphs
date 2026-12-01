# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên / MSSV:** người học cần điền trước khi nộp.
**Provider / model:** OpenAI · `gpt-5-mini` (strong), `gpt-5-nano` (fast).

## 0. Đọc repository và corpus

Benchmark dùng cùng generator/judge; chỉ context retrieval thay đổi. `llm.imap()` gộp token/cost worker vào usage của caller. Mỗi page có `slug`, `title`, `section`, `markdown`, `prev/next`, `links`, `symbols`; graph dùng metadata links/symbols, agent dùng links, BM25 dùng chunks.

Corpus có 110 pages, 16 cặp near-duplicate; shortest `examples-teammessages` (105 ký tự), longest `graph-nexus-timeline-js-api` (41,246 ký tự). Các bản Timeline gần trùng và bằng chứng phân tán làm chunk retrieval khó.

## 1. Chunking và agentic retrieval

`heading_chunks` giữ breadcrumb và code fence; BM25 dùng Okapi, tokenizer tách camelCase/dotted API names, RRF hợp nhất rankings. Agent có judge JSON fallback, evidence cap và dừng khi answer, hết bước hoặc tool không thêm evidence.

## 2. Wiki và graph

Wiki có 110/110 notes, 22 topic files, 16 duplicate pairs, 3 conflict lines. `frameworks.md` và `time.md` ban đầu rỗng do `finish_reason=length`; lệnh scoped 4,096 tokens với `require_complete` đã tạo lại hai bài có nội dung, structure và citation nguồn hợp lệ mà không chạy lại 20 topic còn lại.

Graph đầy đủ: 110 pages, 733 nodes, 2,342 edges, 270 LLM edges, 110 checkpoints. Graph q11 conflict đạt 0.5; flat/agent/wiki đạt 0.0.

## 3. Benchmark

`out/bench_results.jsonl` có 150 latest rows, đủ 6 systems × 25 questions, zero latest errors.

| system | accuracy | gold-page recall | latency (s) | calls | tokens in / out | cost / q |
|---|---:|---:|---:|---:|---:|---:|
| closed_book | 12% | 0% | 7.29 | 1.0 | 51 / 478 | $0.0010 |
| flat | 30% | 93% | 6.56 | 1.0 | 999 / 438 | $0.0011 |
| agentic | 26% | 92% | 9.33 | 2.0 | 1,544 / 739 | $0.0012 |
| wiki | 24% | 83% | 6.29 | 1.0 | 1,718 / 397 | $0.0012 |
| graph | 34% | 83% | 5.90 | 1.0 | 2,141 / 380 | $0.0013 |
| hybrid | 30% | 96% | 6.79 | 1.0 | 2,294 / 434 | $0.0014 |

Graph đứng đầu accuracy; hybrid có recall cao nhất nhưng không cao hơn graph, nên recall không tự giải thích correctness. Unanswerable q24/q25 được các retrieval systems abstain đúng. Chi phí index ghi nhận: Wiki $0.1628 (46 calls, 77,872 / 63,317 tokens), Graph $0.0568 (111 calls, 111,761 / 14,442 tokens).

## 4. Giới hạn và khuyến nghị

Mẫu 25 câu nhỏ và judge cùng model với generator có thể thiên lệch. Người học phải kiểm tra tay 5 quyết định judge và tính break-even trước khi nộp. Với corpus này, graph phù hợp khi cần conflict/provenance; flat là baseline rẻ và recall cao.
