# Changelog

## 0.2.0

- Euclidean and Manhattan search returned the farthest vectors first; now the
  nearest.
- Vectors of different length, non-finite or (for cosine and Jaccard) all-zero
  vectors and unknown ids are errors or `None`, not truncated or scored 0.
- `top_k = 0` returns nothing; `cluster` is deterministic and stops when stable.
- Breaking: functions return `Result`/`Option`; the unused
  `SimConfig::dimensions` is gone.
