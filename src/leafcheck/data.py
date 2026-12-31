"""Download the photos and the image model, all pinned to exact versions."""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import struct
import time
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from PIL import ExifTags, Image, UnidentifiedImageError

LABELS = ["angular_leaf_spot", "bean_rust", "healthy"]
SPLITS = ["train", "validation", "test"]

_BEANS = (
    "https://huggingface.co/datasets/AI-Lab-Makerere/beans/resolve/"
    "27aa014ce09b193e1a6f58112d4a66e0eddb69c5/data/"
)
_MODEL = (
    "https://huggingface.co/onnx-community/dinov2-small/resolve/"
    "8b1f705a3a7f6f062f6bdd21986c1583d3ef105d/onnx/model_quantized.onnx"
)
FILES = {
    "train.zip": (
        _BEANS + "train.zip",
        "284fe8456ce20687f4367ae7ad94a64577e7f9fde2c2c6b1c74340ab5dc82715",
    ),
    "validation.zip": (
        _BEANS + "validation.zip",
        "90b7aa1c26d91d9afff07a30bbc67a5ea34f1f1397f068d8675be09d7d0c602d",
    ),
    "test.zip": (
        _BEANS + "test.zip",
        "ca67b15d960d1e2fd9d23fd8498ce86818ead90755c630a43baf19ec4af09312",
    ),
    "dinov2-small.onnx": (
        _MODEL,
        "c179f8f7f592449c4c1bca4cd124a7538021428c5ffb89afde9503935b197efb",
    ),
}

# Leaves of other crops, used to check that the tool refuses them.
_PLANTDOC = "pratikkayal/PlantDoc-Dataset"
_PLANTDOC_COMMIT = "5467f6012d78d1c446145d5f582da6096f852ae8"
_PLANTDOC_LARGEST = 1_000_000  # bytes, to keep the download small


# Phones take up to 200 megapixels now. Pillow refuses above 179 as a possible attack, so set the
# limit where no phone reaches it: a photo is refused above twice this number.
Image.MAX_IMAGE_PIXELS = 200_000_000
# From here on the JPEG decoder may skip detail, which saves most of the memory. The vision model
# sees 256 pixels on the short side, and no photo behind the published scores is this large.
VERY_LARGE = 50_000_000
ENOUGH = (2000, 2000)


class DataError(ValueError):
    """Something is wrong with an input file, with a message that says what."""


@dataclass(frozen=True)
class Photo:
    name: str
    label: str
    image: Image.Image


# How to undo each way a phone notes that it was held (EXIF orientation).
_TURNS = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def _upright(image: Image.Image) -> Image.Image:
    """Only the orientation is read. Pillow's own function also writes all the camera's notes anew,
    and fails on a photo where one of them is damaged."""
    turn = _TURNS.get(image.getexif().get(ExifTags.Base.Orientation))
    return image if turn is None else image.transpose(turn)


def open_photo(source: Path | bytes) -> Image.Image:
    """RGB image, turned the way it was taken. Phones store the rotation separately."""
    try:
        with Image.open(io.BytesIO(source) if isinstance(source, bytes) else source) as image:
            if image.width * image.height > VERY_LARGE:
                image.draft("RGB", ENOUGH)
            return _upright(image).convert("RGB")
    except Image.DecompressionBombError as error:
        raise DataError("the photo has too many pixels. Send a smaller copy") from error
    except UnidentifiedImageError as error:
        if _is_heic(source):
            raise DataError(
                "HEIC photos cannot be read here. Export it as JPEG, or set the iPhone camera "
                "to Formats, Most Compatible"
            ) from error
        raise DataError("not a readable image") from error
    # A damaged file can fail in the middle of its header, where Pillow lets other errors through.
    except (OSError, ValueError, SyntaxError, struct.error) as error:
        raise DataError(f"not a readable image: {error}") from error


def _is_heic(source: Path | bytes) -> bool:
    """The format iPhones save by default. The name is no guide, since apps often change it."""
    if isinstance(source, bytes):
        start = source[:12]
    else:
        with source.open("rb") as file:
            start = file.read(12)
    return start[4:8] == b"ftyp" and start[8:12] in {b"heic", b"heix", b"mif1", b"msf1"}


def _get(url: str, tries: int = 4) -> bytes:
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read()
        # OSError covers a refused connection, a timeout and one that drops while reading.
        except (OSError, http.client.HTTPException):
            if attempt == tries - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def download(folder: Path, name: str) -> Path:
    """Fetch one of FILES and refuse it if the checksum differs."""
    url, sha256 = FILES[name]
    dest = folder / name
    if dest.exists():
        return dest
    folder.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(".part")
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:
        while chunk := response.read(1 << 16):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != sha256:
        partial.unlink()
        raise DataError(f"checksum mismatch for {url}: got {digest.hexdigest()}")
    partial.replace(dest)
    return dest


def download_other_plants(folder: Path, workers: int = 8) -> Path:
    """Test photos from PlantDoc without the bean family, numbered to avoid odd file names."""
    dest = folder / "other_plants.zip"
    if dest.exists():
        return dest
    folder.mkdir(parents=True, exist_ok=True)
    listing = json.loads(
        _get(f"https://api.github.com/repos/{_PLANTDOC}/git/trees/{_PLANTDOC_COMMIT}?recursive=1")
    )
    paths = sorted(
        item["path"]
        for item in listing["tree"]
        if item["path"].startswith("test/")
        and "bean" not in item["path"].lower()
        and item["path"].lower().endswith((".jpg", ".jpeg", ".png"))
        and item["size"] <= _PLANTDOC_LARGEST
    )
    base = f"https://raw.githubusercontent.com/{_PLANTDOC}/{_PLANTDOC_COMMIT}/"
    with ThreadPoolExecutor(workers) as pool:
        bodies = list(pool.map(lambda path: _get(base + urllib.parse.quote(path)), paths))
    partial = dest.with_suffix(".part")
    with zipfile.ZipFile(partial, "w") as archive:
        for number, (path, body) in enumerate(zip(paths, bodies, strict=True)):
            plant = path.split("/")[1].replace(" ", "_").lower()
            archive.writestr(f"{plant}/{number:03d}{Path(path).suffix.lower()}", body)
    partial.replace(dest)
    return dest


def photos(archive: Path) -> Iterator[Photo]:
    """Photos in a zip whose folder names are the labels. Read in memory, never unpacked."""
    if not archive.exists():
        raise DataError(f"{archive} not found. Run `leafcheck download` first.")
    try:
        with zipfile.ZipFile(archive) as files:
            for name in sorted(files.namelist()):
                path = Path(name)
                if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    yield Photo(name, path.parent.name, open_photo(files.read(name)))
    except zipfile.BadZipFile as error:
        raise DataError(
            f"{archive} is damaged. Delete it and run `leafcheck download` again."
        ) from error
