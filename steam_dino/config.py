from dataclasses import asdict, dataclass

DINO_REPOSITORY = "facebookresearch/dino"
DINO_REVISION = "7c446df5b9f45747937fb0d72314eb9f7b66930a"
DINO_CHECKPOINT_BASE_URL = "https://dl.fbaipublicfiles.com/dino"


@dataclass(frozen=True)
class ModelConfig:
    name: str
    hub_name: str
    architecture: str
    patch_size: int
    feature_style: str
    n_last_blocks: int
    avgpool_patchtokens: bool
    embedding_dim: int
    checkpoint_path: str
    resize_size: int = 256
    image_size: int = 224
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)

    @property
    def feature_dim(self) -> int:
        if self.feature_style == "simple":
            return self.embedding_dim
        return self.embedding_dim * (
            self.n_last_blocks + int(self.avgpool_patchtokens)
        )

    @property
    def checkpoint_url(self) -> str:
        return f"{DINO_CHECKPOINT_BASE_URL}/{self.checkpoint_path}"

    def to_dict(self) -> dict:
        result = asdict(self)
        result["feature_dim"] = self.feature_dim
        result["checkpoint_url"] = self.checkpoint_url
        return result


def _make_config(
    name: str,
    architecture: str,
    patch_size: int,
    feature_style: str,
) -> ModelConfig:
    is_small = architecture == "vit_small"
    size_slug = "s" if is_small else "b"
    embedding_dim = 384 if is_small else 768
    checkpoint_stem = (
        f"dino_deitsmall{patch_size}_pretrain"
        if is_small
        else f"dino_vitbase{patch_size}_pretrain"
    )
    return ModelConfig(
        name=name,
        hub_name=f"dino_vit{size_slug}{patch_size}",
        architecture=architecture,
        patch_size=patch_size,
        feature_style=feature_style,
        n_last_blocks=4 if is_small else 1,
        avgpool_patchtokens=not is_small,
        embedding_dim=embedding_dim,
        checkpoint_path=f"{checkpoint_stem}/{checkpoint_stem}.pth",
    )


_MODEL_SPECS = (
    ("SimpleS16", "vit_small", 16, "simple"),
    ("ComplexS16", "vit_small", 16, "complex"),
    ("SimpleS8", "vit_small", 8, "simple"),
    ("ComplexS8", "vit_small", 8, "complex"),
    ("SimpleB16", "vit_base", 16, "simple"),
    ("ComplexB16", "vit_base", 16, "complex"),
    ("SimpleB8", "vit_base", 8, "simple"),
    ("ComplexB8", "vit_base", 8, "complex"),
)

MODEL_CONFIGS = {
    config.name: config
    for config in (
        _make_config(*spec)
        for spec in _MODEL_SPECS
    )
}


def get_model_config(name: str) -> ModelConfig:
    try:
        return MODEL_CONFIGS[name]
    except KeyError as error:
        available = ", ".join(sorted(MODEL_CONFIGS))
        raise ValueError(f"Unknown model {name!r}. Available models: {available}") from error


def resolve_device(requested: str = "auto") -> str:
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("Device must be 'auto', 'cpu', or 'cuda'")
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return requested
