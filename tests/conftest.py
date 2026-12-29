"""Drawn leaves and a stand-in for the vision model, so the tests need no download."""

import io
import zipfile

import numpy as np
import pytest
from PIL import Image, ImageDraw

from leafcheck.data import LABELS

SPOTS = {"angular_leaf_spot": (90, 60, 30), "bean_rust": (190, 90, 20), "healthy": None}


def draw_leaf(label: str, seed: int, size: int = 300) -> Image.Image:
    rng = np.random.default_rng(seed)
    noise = rng.integers(-25, 25, size=(size, size, 1))
    base = np.clip(np.array([60, 140, 50]) + noise, 0, 255).astype(np.uint8)
    image = Image.fromarray(base, "RGB")
    if colour := SPOTS[label]:
        draw = ImageDraw.Draw(image)
        for x, y in rng.integers(30, size - 50, size=(25, 2)):
            draw.ellipse((x, y, x + 28, y + 28), fill=colour)
    return image


def colour_embedder(images) -> np.ndarray:
    """Average colour and spread: enough to tell the drawn leaves apart."""
    rows = []
    for image in images:
        pixels = np.asarray(image, dtype=np.float32).reshape(-1, 3) / 255
        rows.append(np.concatenate([pixels.mean(axis=0) - 0.5, pixels.std(axis=0)]))
    return np.array(rows)


def make_zip(path, per_label: int, seed: int) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for number, label in enumerate(LABELS):
            for i in range(per_label):
                buffer = io.BytesIO()
                draw_leaf(label, seed + 1000 * number + i).save(buffer, "PNG")
                archive.writestr(f"{label}/{i}.png", buffer.getvalue())


@pytest.fixture(scope="session")
def folder(tmp_path_factory):
    path = tmp_path_factory.mktemp("leaves")
    for seed, (split, count) in enumerate({"train": 12, "validation": 5, "test": 5}.items()):
        make_zip(path / f"{split}.zip", count, 100 * seed)
    with zipfile.ZipFile(path / "other_plants.zip", "w") as archive:
        for i, colour in enumerate([(200, 30, 200), (20, 20, 220), (240, 240, 60)]):
            buffer = io.BytesIO()
            Image.new("RGB", (300, 300), colour).save(buffer, "PNG")
            archive.writestr(f"maize/{i}.png", buffer.getvalue())
    (path / "dinov2-small.onnx").write_bytes(b"")
    return path
