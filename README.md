# Natural-Language Product Search

[![Tests](https://github.com/Duongtom/natural-language-product-search/actions/workflows/tests.yml/badge.svg)](https://github.com/Duongtom/natural-language-product-search/actions/workflows/tests.yml)

Product search that compares four retrieval approaches on the
[Amazon Shopping Queries (ESCI) dataset](https://github.com/amazon-science/esci-data),
where every result is graded by a human as Exact, Substitute, Complement or Irrelevant.
On 1,000 held-out queries searching 58,216 products, hybrid retrieval plus a
cross-encoder reranker lifts **NDCG@10 from 0.496 (BM25) to 0.586 (+18%)**.

## Results (test set, 1,000 queries, 58,216 products)

| System | NDCG@10 | Recall@50 (Exact) | Latency p50 | Latency p95 |
| --- | --- | --- | --- | --- |
| BM25 (keyword) | 0.496 | 0.639 | 51 ms | 92 ms |
| Dense (all-MiniLM-L6-v2 embeddings) | 0.496 | 0.663 | 25 ms | 28 ms |
| Hybrid (BM25 + dense, alpha = 0.5) | 0.544 | 0.717 | 76 ms | 118 ms |
| Hybrid + cross-encoder rerank of top 50 | **0.586** | 0.717 | 886 ms | 1,176 ms |

Latency is per query on a 2-vCPU machine with no GPU. All models run locally, so
there is no per-query API cost. The hybrid weight alpha was chosen on 500 separate
dev queries (`results/dev_alpha_sweep.json`); the test queries were run once.

BM25 and dense search reach the same mean NDCG@10 by coincidence: per query they
differ (dense wins on 44% of queries, BM25 on 47%), which is exactly why combining
them helps.

### Where it still fails (NDCG@10 by query type, `results/ndcg_by_query_type.csv`)

| Query type | Queries | BM25 | Dense | Hybrid | + Rerank |
| --- | --- | --- | --- | --- | --- |
| Contains a number | 193 | 0.556 | 0.547 | 0.605 | 0.658 |
| Long (6+ words) | 59 | 0.513 | 0.490 | 0.525 | 0.600 |
| Other (3-5 words) | 493 | 0.492 | 0.501 | 0.543 | 0.581 |
| Negation (without / no / free) | 86 | 0.484 | 0.456 | 0.506 | 0.546 |
| Short (1-2 words) | 169 | 0.439 | 0.446 | 0.505 | 0.538 |

Typical misses: price limits ("kids toys $5 or less"), needs described in sentences
("big screen, lightweight, high memory..."), typos ("halloween customs" for costumes)
and non-English queries. Price limits and negation are the case for the next step:
an LLM that turns the query into structured filters (`{"price_max": 5}`).

## Data

[Amazon Shopping Queries dataset (ESCI)](https://github.com/amazon-science/esci-data), Reddy et al., 2022. The raw files are not included here; see that repository for its license.

## How to run

```bash
pip install -r requirements.txt
# put the two parquet files from github.com/amazon-science/esci-data in data/
python -m src.data            # builds data/subset/ (fixed seed, reproducible)
python -m src.evaluate dense rerank   # about 45 minutes on 2 CPU cores, writes results/
python -m pytest tests        # metric unit tests
```

## Project layout

| File | What it does |
| --- | --- |
| `src/data.py` | English "small" ESCI subset: 500 dev + 1,000 test queries, their labelled products plus distractor products from 1,500 other queries |
| `src/retrievers.py` | BM25, dense (FAISS exact inner product), hybrid (min-max normalised weighted sum), cross-encoder reranker |
| `src/metrics.py` | NDCG@10 (gains E=3, S=2, C=1, I=0) and Recall@50 of Exact products |
| `src/evaluate.py` | Tunes alpha on dev, evaluates every system once on test, writes results |
| `tests/test_metrics.py` | Unit tests for the metrics |

## Design decisions

- **Dev/test split.** Alpha is tuned on dev only; tuning on test would be data leakage.
- **Distractors.** The corpus includes products from 1,500 extra queries, so each query
  searches about 58k products rather than its own ~20 candidates.
- **Rerank depth vs latency.** Reranking the top 50 adds about 0.04 NDCG@10 but makes
  p95 latency 10x slower on CPU. A real store would rerank fewer items, use a GPU, or
  cache popular queries.

---

# Giải thích bằng tiếng Việt (đọc trước khi phỏng vấn)

## Bài toán
Người mua gõ một câu tự nhiên, ví dụ "skateboard shoes for kids". Hệ thống phải xếp
đúng sản phẩm lên đầu trong 58.216 sản phẩm. Dữ liệu ESCI có người thật chấm từng cặp
(câu tìm kiếm, sản phẩm): **E**xact (đúng), **S**ubstitute (thay thế được),
**C**omplement (đi kèm), **I**rrelevant (không liên quan). Nhờ vậy mình đo được chất
lượng bằng con số, không phải cảm tính.

## 4 hệ thống, mỗi cái giải quyết một điểm yếu của cái trước
1. **BM25:** đếm từ trùng giữa câu tìm và sản phẩm, từ hiếm được tính nặng hơn (giống
   TF-IDF trong 9417). Giỏi với tên hãng, mã sản phẩm. Dở khi người mua dùng từ khác
   ("ấm" và "giữ nhiệt").
2. **Dense / embedding:** model MiniLM biến mỗi câu và mỗi sản phẩm thành một vector
   384 chiều. Câu cùng nghĩa thì vector gần nhau, đo bằng **cosine similarity**. Tìm
   kiếm = tìm vector gần nhất (giống k-NN trong 9417), dùng thư viện FAISS.
3. **Hybrid:** đưa điểm BM25 và điểm embedding về khoảng 0-1 (min-max), rồi cộng có
   trọng số: `alpha * dense + (1 - alpha) * bm25`. Alpha chọn trên tập **dev**
   (thử 0.0 đến 1.0, tốt nhất 0.5).
4. **Reranker (cross-encoder):** đọc **cả câu tìm và sản phẩm cùng lúc** rồi chấm điểm
   liên quan. Chính xác hơn embedding nhưng chậm, nên chỉ chấm lại 50 kết quả đầu.

## Cách đo
- **NDCG@10:** 10 kết quả đầu có xếp sản phẩm tốt nhất lên trên không. Mỗi kết quả
  được điểm theo nhãn (E=3, S=2, C=1, I=0), chia cho log2(vị trí + 1) nên vị trí càng
  thấp càng ít giá trị, rồi chia cho điểm của thứ tự lý tưởng. 1.0 là hoàn hảo.
- **Recall@50:** trong các sản phẩm Exact, bao nhiêu phần trăm lọt top 50. Quan trọng
  vì reranker chỉ xếp lại top 50: sản phẩm không lọt vào thì reranker không cứu được.
  Đó là lý do reranker không đổi Recall@50.
- **Dev và test tách riêng:** chỉnh alpha trên 500 câu dev, chỉ chạy test một lần cuối.
  Chỉnh trên test là data leakage.

## Câu hỏi phỏng vấn có thể gặp
- *Vì sao BM25 và dense bằng điểm nhau mà hybrid lại tốt hơn?* Vì chúng giỏi ở những
  câu khác nhau (mỗi bên thắng gần một nửa số câu), cộng lại thì bù cho nhau.
- *Vì sao không rerank cả 100 hay 1.000 kết quả?* Đánh đổi độ trễ: rerank 50 đã làm
  p95 lên 1,2 giây trên CPU.
- *Bước tiếp theo?* Dùng LLM tách bộ lọc (giá, màu, "không có...") vì đó là nhóm câu
  sai nhiều nhất; deploy thành API bằng FastAPI.
