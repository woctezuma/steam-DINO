import numpy as np

from .config import ModelConfig
from .features import DinoFeatureExtractor
from .search import cosine_topk


def run_smoke_test(images, extractor, expected_dim: int, k: int = 1) -> dict:
    images = list(images)
    if len(images) < 2:
        raise ValueError("At least two images are required")
    if k < 1 or k >= len(images):
        raise ValueError("k must be positive and smaller than the number of images")

    features = np.asarray(extractor.extract_batch(images), dtype=np.float32)
    if features.shape != (len(images), expected_dim):
        raise AssertionError(
            f"Expected feature shape {(len(images), expected_dim)}, got {features.shape}"
        )
    if not np.isfinite(features).all():
        raise AssertionError("Smoke-test features contain non-finite values")
    norms = np.linalg.norm(features, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-5):
        raise AssertionError("Smoke-test features are not L2-normalized")

    scores, indices = cosine_topk(
        features,
        features,
        k=k,
        exclude_self=True,
        batch_size=2,
    )
    if np.any(indices[:, 0] == np.arange(len(images))):
        raise AssertionError("Smoke-test search returned a query as its own neighbor")

    return {
        "num_images": len(images),
        "feature_shape": list(features.shape),
        "nearest_neighbor_indices": indices.tolist(),
        "nearest_neighbor_scores": scores.tolist(),
    }


def smoke_test_paths(
    image_paths,
    config: ModelConfig,
    device: str = "cpu",
    checkpoint_sha256: str | None = None,
    k: int = 1,
) -> dict:
    from PIL import Image

    image_paths = list(image_paths)
    if len(image_paths) < 2:
        raise ValueError("At least two images are required")
    if k < 1 or k >= len(image_paths):
        raise ValueError("k must be positive and smaller than the number of images")

    images = []
    for path in image_paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    extractor = DinoFeatureExtractor(
        config,
        device=device,
        checkpoint_sha256=checkpoint_sha256,
    )
    return run_smoke_test(images, extractor, config.feature_dim, k=k)
