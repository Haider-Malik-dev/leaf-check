"""Accuracy on unseen photos, on damaged photos, and on photos that are not bean leaves."""

from __future__ import annotations

import io
from collections.abc import Callable

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import confusion_matrix

from leafcheck.data import LABELS, Photo
from leafcheck.model import Answer, LeafModel
from leafcheck.quality import problem

# Two photos this similar are most likely the same leaf, taken twice.
SAME_LEAF = 0.95


def _jpeg(image: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    return Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")


def _grainy(image: Image.Image) -> Image.Image:
    """A phone turns the sensor up when there is little light, and the grain with it."""
    pixels = np.asarray(image, dtype=np.float32) * 0.5
    grain = np.random.default_rng(0).normal(0, 20, pixels.shape)
    return _jpeg(Image.fromarray(np.clip(pixels + grain, 0, 255).astype(np.uint8)), 85)


def _moved(image: Image.Image) -> Image.Image:
    """The phone slid sideways by 2% of the photo while the shutter was open."""
    pixels = np.asarray(image, dtype=np.float32)
    steps = range(max(2, round(0.02 * image.width)))
    return Image.fromarray(np.mean([np.roll(pixels, k, axis=1) for k in steps], 0).astype(np.uint8))


DAMAGE: dict[str, Callable[[Image.Image], Image.Image]] = {
    "none": lambda image: image,
    "turned upside down": lambda image: image.rotate(180),
    "saved by a messaging app (JPEG 30)": lambda image: _jpeg(image, 30),
    "half the light": lambda image: ImageEnhance.Brightness(image).enhance(0.5),
    "a quarter of the light": lambda image: ImageEnhance.Brightness(image).enhance(0.25),
    "an eighth of the light": lambda image: ImageEnhance.Brightness(image).enhance(0.125),
    "slightly out of focus": lambda image: image.filter(ImageFilter.GaussianBlur(2)),
    "badly out of focus": lambda image: image.filter(ImageFilter.GaussianBlur(6)),
    "grainy, as at dusk": _grainy,
    "moved while taking it": _moved,
}


def score(labels: list[str], answers: list[Answer], problems: list[str | None]) -> dict:
    """`answered` is the share of photos that get a diagnosis instead of a request to retry."""
    right = np.array([a.label == label for a, label in zip(answers, labels, strict=True)])
    shown = np.array(
        [a.certain and issue is None for a, issue in zip(answers, problems, strict=True)]
    )
    healthy = np.array([a.label == "healthy" for a in answers])
    return {
        "photos": len(labels),
        "accuracy_if_always_answering": float(right.mean()),
        "answered": float(shown.mean()),
        "accuracy_when_answered": float(right[shown].mean()) if shown.any() else None,
        "wrong_diagnoses_shown": int((shown & ~right).sum()),
        # The mistake that costs a harvest.
        "sick_called_healthy": int((shown & healthy & ~right).sum()),
    }


def evaluate(
    embed: Callable[[list[Image.Image]], np.ndarray],
    model: LeafModel,
    test: list[Photo],
    others: list[Photo],
) -> dict:
    labels = [photo.label for photo in test]
    images = [photo.image for photo in test]
    clean = embed(images)
    answers = model.answer(clean)
    nearest = (LeafModel._unit(clean) @ model.known_.T).max(axis=1)
    twin = nearest >= SAME_LEAF
    right = np.array([a.label == label for a, label in zip(answers, labels, strict=True)])

    report: dict = {
        "damage": {},
        "confusion": {
            "labels": LABELS,
            "rows_are_actual": confusion_matrix(
                labels, [a.label for a in answers], labels=LABELS
            ).tolist(),
        },
        "test_photos_with_a_twin_in_training": int(twin.sum()),
        "accuracy_without_twins": float(right[~twin].mean()) if (~twin).any() else None,
    }
    for name, change in DAMAGE.items():
        changed = [change(image) for image in images]
        vectors = clean if name == "none" else embed(changed)
        report["damage"][name] = score(
            labels, model.answer(vectors), [problem(image) for image in changed]
        )
    if others:
        foreign = model.answer(embed([photo.image for photo in others]))
        report["other_plants"] = {
            "photos": len(others),
            "refused": sum(not a.certain for a in foreign) / len(others),
            "refused_by_familiarity_alone": sum(not a.familiar for a in foreign) / len(others),
        }
    return report
