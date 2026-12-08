
from functools import lru_cache

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from .config import PLIP_MODEL, DEVICE


class PLIPEncoder:
    """Shared image/text encoder using the public PLIP checkpoint."""

    def __init__(self):
        if DEVICE == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = DEVICE

        self.processor = CLIPProcessor.from_pretrained(PLIP_MODEL)

        self.model = CLIPModel.from_pretrained(PLIP_MODEL).to(self.device)
        self.model.eval()

        # Get the shared embedding dimension.
        self.embedding_dim = self.model.config.projection_dim

        print(f"PLIP loaded on: {self.device}")
        print(f"Embedding dimension: {self.embedding_dim}")

    @torch.inference_mode()
    def encode_text(self, text: str) -> list[float]:

        inputs = self.processor(
            text=[text],
            return_tensors="pt",
            padding=True,
            truncation=True
        )

        inputs = {
            k: v.to(self.device)
            for k, v in inputs.items()
        }

        # Extract pooled text representation.
        text_outputs = self.model.text_model(**inputs)

        pooled_output = text_outputs.pooler_output

        # Project into the shared image-text embedding space.
        features = self.model.text_projection(pooled_output)

        # Normalize embedding.
        features = torch.nn.functional.normalize(
            features, p=2, dim=-1
        )

        return (
            features[0]
            .cpu()
            .numpy()
            .astype(np.float32)
            .tolist()
        )

    @torch.inference_mode()
    def encode_image(self, image: Image.Image) -> list[float]:

        image = image.convert("RGB")

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        )

        inputs = {
            k: v.to(self.device)
            for k, v in inputs.items()
        }

        # Extract pooled image representation.
        image_outputs = self.model.vision_model(**inputs)

        pooled_output = image_outputs.pooler_output

        # Project into the shared image-text embedding space.
        features = self.model.visual_projection(pooled_output)

        # Normalize embedding.
        features = torch.nn.functional.normalize(
            features, p=2, dim=-1
        )

        return (
            features[0]
            .cpu()
            .numpy()
            .astype(np.float32)
            .tolist()
        )


@lru_cache(maxsize=1)
def get_encoder() -> PLIPEncoder:
    return PLIPEncoder()
