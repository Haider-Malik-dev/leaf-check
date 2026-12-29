"""Reasons to ask for another photo before looking at the leaf at all.

The limits come from damaged copies of the validation photos. They sit where the model starts to
make more mistakes, not where a photo starts to look bad to a person.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

SMALLEST = 200  # pixels on the short side
DARKEST, BRIGHTEST = 20.0, 235.0  # average brightness out of 255
BLURRIEST = 0.2  # see `sharpness`
WIDTH = 128  # finer detail than this is lost on the model anyway


def _grey(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"), dtype=np.float32)


def sharpness(image: Image.Image) -> float:
    """Edge strength of a small copy, relative to its contrast. Out-of-focus photos score low.

    Without the division a dark photo would count as blurred, because its edges are weaker too.
    """
    scale = WIDTH / min(image.size)
    size = tuple(max(3, round(side * scale)) for side in image.size)
    grey = _grey(image.convert("L").resize(size, Image.Resampling.BICUBIC))
    edges = (
        grey[:-2, 1:-1] + grey[2:, 1:-1] + grey[1:-1, :-2] + grey[1:-1, 2:] - 4 * grey[1:-1, 1:-1]
    )
    return float(edges.std() / max(float(grey.std()), 1.0))


def problem(image: Image.Image) -> str | None:
    """What is wrong with the photo, in words for the person holding the phone."""
    if min(image.size) < SMALLEST:
        return f"The photo is too small ({image.width}x{image.height}). Send the original."
    brightness = float(_grey(image).mean())
    if brightness < DARKEST:
        return "The photo is too dark. Take it in daylight."
    if brightness > BRIGHTEST:
        return "The photo is too bright. Keep the sun behind you."
    if sharpness(image) < BLURRIEST:
        return "The photo is blurred. Hold the phone still and tap the leaf to focus."
    return None
