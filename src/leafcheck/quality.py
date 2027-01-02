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
PALEST = 0.03  # see `colourfulness`. The palest bean photo has 0.17, a black and white one 0.
WIDTH = 128  # finer detail than this is lost on the model anyway
PLAIN = 12  # a line whose pixels are this close to one colour belongs to a frame, not a photo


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


def colourfulness(image: Image.Image) -> float:
    """How far the strongest colour stands out from the weakest, relative to the light."""
    pixels = np.asarray(image.resize((WIDTH, WIDTH)), dtype=np.float32)
    strongest, weakest = pixels.max(axis=2), pixels.min(axis=2)
    return float((strongest - weakest).mean() / max(float(strongest.mean()), 1.0))


def _plain_lines(pixels: np.ndarray) -> int:
    """How many lines from the top down have the colour of the first one, give or take."""
    colour = np.median(pixels[0], axis=0)
    plain = (np.abs(pixels - colour) <= PLAIN).all(axis=2).mean(axis=1) >= 0.95
    return len(plain) if plain.all() else int(plain.argmin())


def without_frame(image: Image.Image) -> Image.Image:
    """The photo without a plain border or bars, as a chat or a screenshot puts around it.

    To the model a leaf in a white frame is something it has never seen.
    """
    step = max(1, min(image.size) // 250)
    pixels = np.asarray(image)[::step, ::step].astype(np.int16)
    sideways = pixels.transpose(1, 0, 2)
    bars = [_plain_lines(p) for p in (sideways, pixels, sideways[::-1], pixels[::-1])]
    # One line more, because the photo begins somewhere between two of the lines looked at.
    left, top, right, bottom = ((count + 1) * step if count else 0 for count in bars)
    right, bottom = image.width - right, image.height - bottom
    if min(right - left, bottom - top) < 0.1 * min(image.size):  # nothing but one colour
        return image
    return image.crop((left, top, right, bottom))


def problem(image: Image.Image) -> str | None:
    """What is wrong with the photo, in words for the person holding the phone."""
    if min(image.size) < SMALLEST:
        return f"The photo is too small ({image.width}x{image.height}). Send the original."
    brightness = float(_grey(image).mean())
    if brightness < DARKEST:
        return "The photo is too dark. Take it in daylight."
    if brightness > BRIGHTEST:
        return "The photo is too bright. Keep the sun behind you."
    if colourfulness(image) < PALEST:
        return "The photo is black and white. Send one in colour, without a filter."
    if sharpness(image) < BLURRIEST:
        return "The photo is blurred. Hold the phone still and tap the leaf to focus."
    return None
