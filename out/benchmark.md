# Benchmark results

25 questions · generator = MODEL_STRONG (`gpt-5-mini`) · judge = same model, judge cost excluded

prices (USD per 1M tokens in / out, as recorded per row): strong 0.25 / 2 · fast 0.05 / 0.4

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 12% | 0% | 7.29 | 1.0 | 51 / 478 | 0.0010 | 0 |
| flat | 30% | 93% | 6.56 | 1.0 | 999 / 438 | 0.0011 | 0 |
| agentic | 26% | 92% | 9.33 | 2.0 | 1544 / 739 | 0.0012 | 0 |
| wiki | 24% | 83% | 6.29 | 1.0 | 1718 / 397 | 0.0012 | 0 |
| graph | 34% | 83% | 5.90 | 1.0 | 2141 / 380 | 0.0013 | 0 |
| hybrid | 30% | 96% | 6.79 | 1.0 | 2294 / 434 | 0.0014 | 0 |

## Accuracy by question type

| type | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|---|
| aggregation (n=2) | 0% | 0% | 0% | 50% | 0% | 0% |
| conflict (n=1) | 0% | 0% | 0% | 0% | 50% | 50% |
| cross_component (n=3) | 67% | 17% | 17% | 0% | 0% | 0% |
| multi_hop (n=4) | 25% | 25% | 0% | 0% | 25% | 25% |
| single_hop (n=13) | 0% | 31% | 31% | 23% | 38% | 31% |
| unanswerable (n=2) | 0% | 100% | 100% | 100% | 100% | 100% |

## One-off indexing cost

| index | LLM calls | tokens in / out | LLM time (s) | cost (USD) |
|---|---|---|---|---|
| wiki | 44 | 66668 / 58500 | 804.2 | 0.1504 |
| graph | 111 | 111761 / 14442 | 298.1 | 0.0568 |

## Per-question scores

| id | type | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|---|---|
| q01 | single_hop | 0.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 |
| q02 | single_hop | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| q03 | single_hop | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| q04 | single_hop | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 1.0 |
| q05 | single_hop | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 1.0 |
| q06 | multi_hop | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 1.0 |
| q07 | aggregation | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| q08 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q09 | cross_component | 0.0 | 0.5 | 0.5 | 0.0 | 0.0 | 0.0 |
| q10 | cross_component | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| q11 | conflict | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 0.5 |
| q12 | single_hop | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| q13 | single_hop | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| q14 | cross_component | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| q15 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q16 | single_hop | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| q17 | multi_hop | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| q18 | multi_hop | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| q19 | single_hop | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| q20 | single_hop | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| q21 | aggregation | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 |
| q22 | single_hop | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 |
| q23 | multi_hop | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| q24 | unanswerable | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q25 | unanswerable | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

Prices come from PRICE_* in .env at run time (placeholders unless you set them); indexing cost is priced when the index is built. Latency = max(wall time, recorded LLM time): cache hits replay the original call latency.
