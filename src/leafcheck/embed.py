"""Turn a photo into numbers with a small vision model that runs without a network."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import onnxruntime
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
RESIZE, CROP = 256, 224


def prepare(image: Image.Image) -> np.ndarray:
    """Resize the short side, cut the middle square, normalise. Channels first."""
    scale = RESIZE / min(image.size)
    size = tuple(max(RESIZE, round(side * scale)) for side in image.size)
    image = image.resize(size, Image.Resampling.BICUBIC)
    left, top = (image.width - CROP) // 2, (image.height - CROP) // 2
    image = image.crop((left, top, left + CROP, top + CROP))
    pixels = np.asarray(image, dtype=np.float32) / 255
    return ((pixels - MEAN) / STD).transpose(2, 0, 1)


class Embedder:
    """DINOv2 small, 24 MB. It was trained without labels, so it knows nothing about beans."""

    def __init__(self, model: Path, threads: int = 0) -> None:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = onnxruntime.InferenceSession(
            str(model), options, providers=["CPUExecutionProvider"]
        )
        self.input = self.session.get_inputs()[0].name

    def __call__(self, images: Iterable[Image.Image]) -> np.ndarray:
        """One row per image: the summary token next to the average of the patch tokens."""
        rows = []
        for image in images:
            (tokens,) = self.session.run(
                ["last_hidden_state"], {self.input: prepare(image)[np.newaxis]}
            )
            summary, patches = tokens[0, 0], tokens[0, 1:].mean(axis=0)
            rows.append(
                np.concatenate(
                    [summary / np.linalg.norm(summary), patches / np.linalg.norm(patches)]
                )
            )
        return np.array(rows, dtype=np.float32).reshape(len(rows), -1)
