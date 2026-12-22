import numpy as np

from .artifacts import download_verified, validate_sha256
from .config import DINO_REPOSITORY, DINO_REVISION, ModelConfig, resolve_device


class DinoFeatureExtractor:
    def __init__(
        self,
        config: ModelConfig,
        device: str = "auto",
        checkpoint_sha256: str | None = None,
    ):
        import torch
        from torchvision import transforms

        self.config = config
        self.device = resolve_device(device)
        self.checkpoint_sha256 = (
            validate_sha256(checkpoint_sha256)
            if checkpoint_sha256 is not None
            else None
        )
        repository = f"{DINO_REPOSITORY}:{DINO_REVISION}"
        pretrained = self.checkpoint_sha256 is None
        self.model = torch.hub.load(
            repository,
            config.hub_name,
            source="github",
            trust_repo=True,
            pretrained=pretrained,
            verbose=False,
        )
        if self.checkpoint_sha256 is not None:
            checkpoint_path = download_verified(
                config.checkpoint_url,
                f"{torch.hub.get_dir()}/checkpoints/{config.checkpoint_path.rsplit('/', 1)[-1]}",
                self.checkpoint_sha256,
            )
            state_dict = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )
            self.model.load_state_dict(state_dict, strict=True)

        self.model.eval()
        self.model.to(self.device)
        for parameter in self.model.parameters():
            parameter.requires_grad = False

        self.preprocess = transforms.Compose(
            [
                transforms.Resize(
                    config.resize_size,
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.CenterCrop(config.image_size),
                transforms.ToTensor(),
                transforms.Normalize(config.mean, config.std),
            ]
        )
        self.torch = torch

    def extract_batch(self, images) -> np.ndarray:
        images = list(images)
        if not images:
            return np.empty((0, self.config.feature_dim), dtype=np.float32)
        batch = self.torch.stack(
            [self.preprocess(image.convert("RGB")) for image in images]
        ).to(self.device)

        with self.torch.inference_mode():
            if self.config.feature_style == "simple":
                features = self.model(batch)
            else:
                intermediate = self.model.get_intermediate_layers(
                    batch,
                    self.config.n_last_blocks,
                )
                output = [layer[:, 0] for layer in intermediate]
                if self.config.avgpool_patchtokens:
                    output.append(intermediate[-1][:, 1:].mean(dim=1))
                features = self.torch.cat(output, dim=-1)

            if features.ndim != 2 or features.shape[1] != self.config.feature_dim:
                raise RuntimeError(
                    f"Expected feature dimension {self.config.feature_dim}, got {tuple(features.shape)}"
                )
            norms = features.norm(dim=-1, keepdim=True)
            if self.torch.any(norms == 0):
                raise ValueError("Model produced a zero-norm feature vector")
            features = features / norms

        result = features.cpu().numpy().astype(np.float32, copy=False)
        if not np.isfinite(result).all():
            raise ValueError("Model produced non-finite features")
        return result

    def extract(self, image) -> np.ndarray:
        return self.extract_batch([image])[0]
