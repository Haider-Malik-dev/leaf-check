import numpy as np
import pytest
from PIL import Image

from leafcheck.embed import CROP, MEAN, STD, prepare


@pytest.mark.parametrize("size", [(500, 500), (300, 900), (900, 300), (100, 101), (257, 256)])
def test_any_shape_becomes_the_model_input(size):
    assert prepare(Image.new("RGB", size)).shape == (3, CROP, CROP)


def test_the_middle_is_kept_and_normalised():
    image = Image.new("RGB", (768, 256), "black")
    image.paste((255, 255, 255), (256, 0, 512, 256))
    middle = prepare(image)[:, CROP // 2, CROP // 2]
    np.testing.assert_allclose(middle, (1 - MEAN) / STD, rtol=1e-3)
