import numpy as np


def _as_feature_matrix(features, name: str) -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional matrix")
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains non-finite values")
    return matrix


def normalize_rows(features) -> np.ndarray:
    matrix = np.array(_as_feature_matrix(features, "features"), copy=True)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Feature vectors must have non-zero norms")
    matrix /= norms
    return matrix


def cosine_topk(
    query_features,
    index_features,
    k: int = 10,
    exclude_self: bool = False,
    batch_size: int = 128,
    _normalized: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    queries = _as_feature_matrix(query_features, "query_features")
    index = _as_feature_matrix(index_features, "index_features")
    if queries.shape[1] != index.shape[1]:
        raise ValueError("Query and index feature dimensions must match")
    if k < 1 or k > index.shape[0]:
        raise ValueError("k must be between 1 and the number of index rows")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if exclude_self:
        if queries.shape != index.shape or not np.array_equal(queries, index):
            raise ValueError("exclude_self requires identical query and index matrices")
        if k >= index.shape[0]:
            raise ValueError("k must be smaller than the number of rows when exclude_self is true")

    if _normalized:
        normalized_index = index
        normalized_queries = queries
    else:
        normalized_index = normalize_rows(index)
        normalized_queries = (
            normalized_index if exclude_self else normalize_rows(queries)
        )
    all_scores = np.empty((queries.shape[0], k), dtype=np.float32)
    all_indices = np.empty((queries.shape[0], k), dtype=np.int64)

    for start in range(0, queries.shape[0], batch_size):
        stop = min(start + batch_size, queries.shape[0])
        scores = normalized_queries[start:stop] @ normalized_index.T
        if exclude_self:
            rows = np.arange(stop - start)
            columns = np.arange(start, stop)
            scores[rows, columns] = -np.inf

        if k < index.shape[0]:
            candidate_indices = np.argpartition(scores, -k, axis=1)[:, -k:]
        else:
            candidate_indices = np.repeat(
                np.arange(index.shape[0])[None, :],
                stop - start,
                axis=0,
            )
        candidate_scores = np.take_along_axis(scores, candidate_indices, axis=1)

        for row in range(stop - start):
            order = np.lexsort(
                (candidate_indices[row], -candidate_scores[row])
            )
            selected = candidate_indices[row, order]
            all_indices[start + row] = selected
            all_scores[start + row] = candidate_scores[row, order]

    return all_scores, all_indices
