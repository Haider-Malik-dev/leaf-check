import io

import numpy as np
import pytest
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from leafcheck.quality import problem, sharpness, without_frame
from tests.conftest import draw_leaf


@pytest.fixture
def photo() -> Image.Image:
    """Detail at every scale and some green, as in a real photo. A drawn leaf is too flat to tell
    blur by."""
    rng = np.random.default_rng(0)
    layers = [
        np.asarray(
            Image.fromarray(rng.integers(0, 256, (cells, cells), dtype=np.uint8)).resize(
                (500, 500), Image.Resampling.BICUBIC
            ),
            dtype=float,
        )
        for cells in (8, 32, 125, 500)
    ]
    grey = np.mean(layers, axis=0)
    return Image.fromarray(np.stack([0.8 * grey, grey, 0.6 * grey], axis=2).astype(np.uint8))


def _blur(image: Image.Image, radius: float) -> Image.Image:
    return image.filter(ImageFilter.GaussianBlur(radius))


def test_a_good_photo_has_no_problem(photo):
    assert problem(photo) is None
    assert problem(draw_leaf("bean_rust", 1)) is None


@pytest.mark.parametrize(
    ("change", "word"),
    [
        (lambda i: i.resize((90, 90)), "too small"),
        (lambda i: ImageEnhance.Brightness(i).enhance(0.1), "too dark"),
        (lambda i: Image.new("RGB", i.size, (250, 250, 250)), "too bright"),
        (lambda i: _blur(i, 8), "blurred"),
        (lambda i: i.convert("L").convert("RGB"), "black and white"),
    ],
)
def test_each_problem_is_named(photo, change, word):
    assert word in problem(change(photo))


@pytest.mark.parametrize("colour", [(255, 255, 255), (0, 0, 0), (17, 27, 33)])
@pytest.mark.parametrize("bars", [(0, 300), (200, 0), (60, 20, 0, 400)])
def test_the_bars_of_a_screenshot_are_cut_off(photo, colour, bars):
    buffer = io.BytesIO()
    ImageOps.expand(photo, bars, colour).save(buffer, "JPEG", quality=60)
    found = without_frame(Image.open(buffer).convert("RGB"))
    assert all(490 <= side <= 505 for side in found.size)


def test_a_photo_without_a_frame_stays_whole(photo):
    assert without_frame(photo).size == photo.size
    dark = Image.new("RGB", (400, 300), (3, 3, 3))
    assert without_frame(dark).size == dark.size
    assert "too dark" in problem(without_frame(dark))


def test_sharpness_falls_with_blur(photo):
    values = [sharpness(_blur(photo, radius)) for radius in (0, 2, 4, 6, 8)]
    assert values == sorted(values, reverse=True)


def test_a_photo_the_model_can_still_read_is_let_through(photo):
    assert problem(_blur(photo, 2)) is None


def test_a_dark_or_pale_photo_still_has_colour(photo):
    assert problem(ImageEnhance.Brightness(photo).enhance(0.25)) is None
    assert problem(ImageEnhance.Color(photo).enhance(0.3)) is None


def test_a_dark_photo_is_not_mistaken_for_a_blurred_one(photo):
    darker = ImageEnhance.Brightness(photo).enhance(0.4)
    assert sharpness(darker) == pytest.approx(sharpness(photo), rel=0.05)
    assert problem(darker) is None
