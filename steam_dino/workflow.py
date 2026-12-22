import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .artifacts import sha256_file, validate_sha256
from .config import DINO_REPOSITORY, DINO_REVISION, ModelConfig, get_model_config
from .evaluation import benchmark_call, evaluate_rankings
from .features import DinoFeatureExtractor
from .search import cosine_topk, normalize_rows

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class FeatureIndex:
    app_ids: tuple[str, ...]
    features: np.ndarray
    metadata: dict
    normalized_features: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "normalized_features",
            normalize_rows(self.features),
        )


def _metadata_path(features_path: Path) -> Path:
    return features_path.with_suffix(".json")


def _atomic_save_npy(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, values, allow_pickle=False)
    temporary.replace(path)


def _atomic_write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _image_paths(image_dir: Path) -> list[Path]:
    paths = [
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
    ]
    if not paths:
        raise ValueError(f"No JPG, JPEG, or PNG images found in {image_dir}")
    for path in paths:
        if not path.stem.isdigit():
            raise ValueError(f"Image filename must be a numeric Steam app ID: {path.name}")
    paths.sort(key=lambda path: int(path.stem))
    app_ids = [str(int(path.stem)) for path in paths]
    if len(app_ids) != len(set(app_ids)):
        raise ValueError("Image filenames contain duplicate Steam app IDs")
    return paths


def extract_directory(
    image_dir,
    output_path,
    config: ModelConfig,
    device: str = "auto",
    batch_size: int = 16,
    checkpoint_sha256: str | None = None,
) -> FeatureIndex:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    image_dir = Path(image_dir)
    output_path = Path(output_path)
    paths = _image_paths(image_dir)
    app_ids = tuple(str(int(path.stem)) for path in paths)
    extractor = DinoFeatureExtractor(
        config,
        device=device,
        checkpoint_sha256=checkpoint_sha256,
    )

    from PIL import Image

    batches = []
    for start in range(0, len(paths), batch_size):
        images = []
        for path in paths[start:start + batch_size]:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        batches.append(extractor.extract_batch(images))
    features = np.concatenate(batches).astype(np.float32, copy=False)
    _atomic_save_npy(output_path, features)

    metadata = {
        "format_version": 1,
        "model": config.to_dict(),
        "dino_repository": DINO_REPOSITORY,
        "dino_revision": DINO_REVISION,
        "app_ids": list(app_ids),
        "num_images": len(app_ids),
        "feature_dim": config.feature_dim,
        "features_file": output_path.name,
        "features_sha256": sha256_file(output_path),
        "checkpoint_sha256": (
            validate_sha256(checkpoint_sha256)
            if checkpoint_sha256 is not None
            else None
        ),
    }
    _atomic_write_json(_metadata_path(output_path), metadata)
    return FeatureIndex(app_ids=app_ids, features=features, metadata=metadata)


def load_feature_index(features_path, expected_model: str | None = None) -> FeatureIndex:
    features_path = Path(features_path)
    metadata_path = _metadata_path(features_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("format_version") != 1:
        raise ValueError("Unsupported feature-index format version")
    if metadata.get("dino_revision") != DINO_REVISION:
        raise ValueError("Feature index was created with a different DINO revision")
    if metadata.get("features_file") != features_path.name:
        raise ValueError("Feature-index metadata refers to a different filename")
    expected_digest = metadata.get("features_sha256")
    if not expected_digest or sha256_file(features_path) != expected_digest:
        raise ValueError("Feature file failed its metadata SHA-256 verification")

    model_name = metadata.get("model", {}).get("name")
    config = get_model_config(model_name)
    if expected_model is not None and model_name != expected_model:
        raise ValueError(
            f"Expected model {expected_model}, but index uses {model_name}"
        )

    features = np.load(features_path, allow_pickle=False)
    if features.ndim != 2 or features.shape[1] != config.feature_dim:
        raise ValueError(
            f"Expected a matrix with {config.feature_dim} columns, got {features.shape}"
        )
    if not np.isfinite(features).all():
        raise ValueError("Feature index contains non-finite values")
    app_ids = tuple(str(value) for value in metadata.get("app_ids", []))
    if len(app_ids) != features.shape[0] or len(app_ids) != len(set(app_ids)):
        raise ValueError("Feature-index app IDs do not match the feature matrix")
    return FeatureIndex(app_ids=app_ids, features=features, metadata=metadata)


def similar_games(index: FeatureIndex, query_app_id, k: int = 10) -> list[dict]:
    query_app_id = str(query_app_id)
    if query_app_id not in index.app_ids:
        raise ValueError(f"Query app ID {query_app_id} is not present in the index")
    if k < 1 or k >= len(index.app_ids):
        raise ValueError("k must be positive and smaller than the index size")
    query_position = index.app_ids.index(query_app_id)
    scores, indices = cosine_topk(
        index.normalized_features[query_position:query_position + 1],
        index.normalized_features,
        k=k + 1,
        batch_size=1,
        _normalized=True,
    )
    results = []
    for score, position in zip(scores[0], indices[0]):
        if position == query_position:
            continue
        results.append(
            {
                "app_id": index.app_ids[position],
                "score": float(score),
            }
        )
        if len(results) == k:
            break
    return results


def find_unique_games(index: FeatureIndex, limit: int = 250) -> list[dict]:
    if limit < 1:
        raise ValueError("limit must be positive")
    if len(index.app_ids) < 2:
        raise ValueError("At least two indexed games are required")
    scores, indices = cosine_topk(
        index.normalized_features,
        index.normalized_features,
        k=1,
        exclude_self=True,
        _normalized=True,
    )
    order = np.lexsort((np.asarray(index.app_ids), scores[:, 0]))
    results = []
    for position in order[:limit]:
        neighbor = indices[position, 0]
        results.append(
            {
                "app_id": index.app_ids[position],
                "nearest_app_id": index.app_ids[neighbor],
                "similarity": float(scores[position, 0]),
            }
        )
    return results


def export_matches(
    index: FeatureIndex,
    output_dir,
    num_neighbors: int = 100,
    batch_size: int = 128,
) -> dict:
    if num_neighbors < 1 or num_neighbors >= len(index.app_ids):
        raise ValueError("num_neighbors must be positive and smaller than the index size")
    output_dir = Path(output_dir)
    scores, indices = cosine_topk(
        index.normalized_features,
        index.normalized_features,
        k=num_neighbors,
        exclude_self=True,
        batch_size=batch_size,
        _normalized=True,
    )
    indices_path = output_dir / "matches.npy"
    scores_path = output_dir / "scores.npy"
    app_ids_path = output_dir / "app_ids.json"
    metadata_path = output_dir / "matches.json"
    _atomic_save_npy(indices_path, indices.astype(np.int32))
    _atomic_save_npy(scores_path, scores.astype(np.float32))
    _atomic_write_json(app_ids_path, list(index.app_ids))
    metadata = {
        "format_version": 1,
        "model": index.metadata["model"]["name"],
        "dino_revision": DINO_REVISION,
        "features_sha256": index.metadata["features_sha256"],
        "num_neighbors": num_neighbors,
        "exclude_self": True,
        "matches_sha256": sha256_file(indices_path),
        "scores_sha256": sha256_file(scores_path),
    }
    _atomic_write_json(metadata_path, metadata)
    return {
        "app_ids": str(app_ids_path),
        "matches": str(indices_path),
        "scores": str(scores_path),
        "metadata": str(metadata_path),
    }


def benchmark_index(
    index: FeatureIndex,
    k: int = 10,
    query_count: int = 32,
    batch_size: int = 128,
) -> dict:
    if query_count < 1:
        raise ValueError("query_count must be positive")
    query_count = min(query_count, len(index.app_ids))
    k = min(k, len(index.app_ids))
    queries = index.normalized_features[:query_count]
    _, benchmark = benchmark_call(
        lambda: cosine_topk(
            queries,
            index.normalized_features,
            k=k,
            batch_size=batch_size,
            _normalized=True,
        )
    )
    return {
        "model": index.metadata["model"]["name"],
        "index_size": len(index.app_ids),
        "query_count": query_count,
        "k": k,
        "batch_size": batch_size,
        **benchmark.to_dict(),
    }


def compare_indexes(
    indexes,
    relevance: dict,
    k: int = 10,
    ranking_depth: int = 100,
    query_count: int = 32,
    batch_size: int = 128,
) -> list[dict]:
    indexes = list(indexes)
    if not indexes:
        raise ValueError("At least one feature index is required")
    if k < 1:
        raise ValueError("k must be positive")
    if ranking_depth < k:
        raise ValueError("ranking_depth must be greater than or equal to k")

    normalized_relevance = {
        str(query): [str(item) for item in values]
        for query, values in relevance.items()
    }
    rows = []
    for index in indexes:
        if len(index.app_ids) <= k:
            raise ValueError("Each index must contain more rows than k")
        depth = min(ranking_depth, len(index.app_ids) - 1)
        query_ids = [
            query
            for query in normalized_relevance
            if query in index.app_ids
        ]
        rankings = {
            query: [
                result["app_id"]
                for result in similar_games(index, query, k=depth)
            ]
            for query in query_ids
        }
        evaluation = evaluate_rankings(
            rankings,
            normalized_relevance,
            k=k,
        )
        benchmark = benchmark_index(
            index,
            k=k,
            query_count=query_count,
            batch_size=batch_size,
        )
        rows.append(
            {
                "model": index.metadata["model"]["name"],
                "k": k,
                "ranking_depth": depth,
                "recall_at_k": evaluation.recall_at_k,
                "mrr": evaluation.mrr,
                "evaluated_queries": evaluation.evaluated_queries,
                "skipped_queries": evaluation.skipped_queries,
                "elapsed_seconds": benchmark["elapsed_seconds"],
                "peak_python_memory_bytes": benchmark["peak_python_memory_bytes"],
            }
        )
    return rows
