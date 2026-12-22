# Quantitative evaluation

The original model ranking in the README is qualitative. Comparable Recall@k and MRR values require ground-truth relevance judgments; the repository does not include a labeled benchmark, so no new accuracy ranking is fabricated here.

## Relevance judgments

Create `data/relevance.json` mapping each query app ID to relevant app IDs. IDs are treated as strings so JSON object keys and ranking entries compare consistently.

```json
{
  "570": ["730", "1245620"],
  "730": ["570", "1245620"]
}
```

Generate rankings with the same feature index and exclude the query itself:

```python
import json
from pathlib import Path

from steam_dino.workflow import load_feature_index, similar_games

index = load_feature_index("data/features.SimpleB16.npy")
query_ids = ["570", "730"]
rankings = {
    query_id: [
        result["app_id"]
        for result in similar_games(index, query_id, k=100)
    ]
    for query_id in query_ids
}
Path("data/rankings.json").write_text(
    json.dumps(rankings, indent=2) + "\n",
    encoding="utf-8",
)
```

Evaluate them:

```bash
.venv/bin/python -m steam_dino evaluate \
  --rankings data/rankings.json \
  --relevance data/relevance.json \
  --k 10
```

The output contains:

- `recall_at_k`: mean fraction of relevant items retrieved in the top k.
- `mrr`: mean reciprocal rank of the first relevant item.
- `evaluated_queries`: queries with both rankings and at least one relevant item.
- `skipped_queries`: relevance queries skipped because rankings or relevant items are missing.

By default, the query app ID is removed from both rankings and relevance judgments, and duplicate ranked IDs are ignored. Use `--include-query` only when self-retrieval is intentionally part of the benchmark.

## Runtime and memory

Benchmark each model with a separately extracted feature index:

```bash
.venv/bin/python -m steam_dino benchmark \
  --features data/features.SimpleB16.npy \
  --k 10 \
  --query-count 32 \
  --batch-size 128
```

The result records model, index size, query count, k, batch size, elapsed seconds, and peak Python allocator memory. Each `FeatureIndex` caches its L2-normalized matrix, so repeated queries and comparisons do not renormalize the full index. Benchmarks measure cosine search over that cached matrix; feature extraction and initial normalization are timed separately when needed.

## Compare models

Pass two or more independently extracted feature indexes and the same relevance file to generate rankings separately for every model and emit a comparison table:

```bash
.venv/bin/python -m steam_dino compare \
  --features data/features.SimpleB16.npy data/features.ComplexB16.npy \
  --relevance data/relevance.json \
  --k 10 \
  --ranking-depth 100 \
  --query-count 32 \
  --batch-size 128 \
  --format markdown
```

The table contains `Model`, `Recall@k`, `MRR`, `Elapsed seconds`, and `Peak Python memory bytes`. Use `--format json` to also include ranking depth and evaluated/skipped query counts. `ranking_depth` must be at least k; MRR is computed over the generated ranking up to that depth.

Peak Python allocator memory is not total process RSS and does not include every allocator used by native libraries. For hardware comparisons, also record the device, PyTorch version, batch size, and external process peak RSS. Use the same queries, relevance judgments, k, ranking depth, and batch size for every model.
