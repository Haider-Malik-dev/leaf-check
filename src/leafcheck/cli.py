"""Command line interface."""

from __future__ import annotations

import functools
import json
import sys
import zipfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from http.client import HTTPException
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np
import typer
from PIL import Image

from leafcheck import data
from leafcheck.embed import Embedder
from leafcheck.evaluate import evaluate as run_evaluation
from leafcheck.model import Answer, LeafModel
from leafcheck.quality import problem, without_frame

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)

DataPath = Annotated[Path, typer.Option("--data", help="Folder written by `leafcheck download`")]
DEFAULT_DATA = Path("data")
DEFAULT_MODEL = Path("models/leafcheck.joblib")
# Windows saves photos from a chat as .jfif. The last two are there to say that they are not read.
PHOTO_ENDINGS = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".heic", ".heif"}

NAMES = {
    "angular_leaf_spot": "angular leaf spot",
    "bean_rust": "bean rust",
    "healthy": "healthy leaf",
}


def _fail(message: str) -> typer.Exit:
    typer.echo(message, err=True)
    return typer.Exit(2)


def _writable(path: Path) -> None:
    """Try the file a command will write before the minutes it takes to fill it."""
    new = not path.exists()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.open("ab").close()
    except OSError as error:
        raise _fail(f"cannot write {path}: {error.strerror}") from error
    if new:
        path.unlink()


@app.callback()
def _utf8_output() -> None:
    # Windows gives pipes the local code page, which cannot hold every file name.
    sys.stdout.reconfigure(encoding="utf-8")


def _embedder(folder: Path) -> Embedder:
    path = folder / "dinov2-small.onnx"
    if not path.exists():
        raise _fail(f"{path} not found. Run `leafcheck download` first.")
    try:
        return Embedder(path)
    except Exception as error:  # onnxruntime has a class of its own for every way to fail
        raise _fail(
            f"{path} is not a readable vision model. Delete it and run `leafcheck download` again."
        ) from error


def _open_model(path: Path) -> LeafModel:
    try:
        # joblib files run code when loaded. Only open models you trained yourself.
        model = joblib.load(path)
    except Exception as error:  # a file that is cut short or not a model can raise anything
        raise _fail(f"{path} is not a readable model. Run `leafcheck train` again.") from error
    if not isinstance(model, LeafModel):
        raise _fail(f"{path} holds something else than a model of bean leaves.")
    return model


def _vectors(folder: Path, split: str, embed: Embedder) -> tuple[np.ndarray, list[str]]:
    """Embeddings of one split, kept on disk because they take minutes to compute."""
    cache = folder / f"{split}.npz"
    if cache.exists():
        try:
            with np.load(cache) as stored:
                return stored["vectors"], stored["labels"].tolist()
        except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile) as error:
            raise _fail(f"{cache} is not readable. Delete it, and it is made again.") from error
    photos = list(data.photos(folder / f"{split}.zip"))
    vectors = embed(photo.image for photo in photos)
    labels = [photo.label for photo in photos]
    # Named only once it is complete, or stopping here would break every later run.
    partial = cache.with_suffix(".part")
    with partial.open("wb") as file:
        np.savez_compressed(file, vectors=vectors, labels=np.array(labels))
    partial.replace(cache)
    return vectors, labels


def _fit(folder: Path, embed: Embedder) -> tuple[LeafModel, float]:
    vectors, labels = _vectors(folder, "train", embed)
    held_out, held_out_labels = _vectors(folder, "validation", embed)
    model = LeafModel().fit(vectors, labels).set_limit(held_out)
    right = [a.label == b for a, b in zip(model.answer(held_out), held_out_labels, strict=True)]
    return model, float(np.mean(right))


@app.command()
def download(folder: DataPath = DEFAULT_DATA) -> None:
    """Fetch the photos (180 MB), the vision model (24 MB) and leaves of other plants."""
    try:
        for name in data.FILES:
            typer.echo(f"saved {data.download(folder, name)}")
        typer.echo(f"saved {data.download_other_plants(folder)}")
    except (OSError, HTTPException, data.DataError) as error:
        raise _fail(
            f"download failed: {error}\n"
            "Run `leafcheck download` again to go on; finished files are kept."
        ) from error


@app.command()
def evaluate(
    folder: DataPath = DEFAULT_DATA,
    out: Annotated[Path, typer.Option(help="Where to write the scores")] = Path(
        "reports/scores.json"
    ),
) -> None:
    """Score the model on the test photos, damaged copies of them, and other plants."""
    _writable(out)
    embed = _embedder(folder)
    try:
        model, validation = _fit(folder, embed)
        test = list(data.photos(folder / "test.zip"))
        others = list(data.photos(folder / "other_plants.zip"))
    except data.DataError as error:
        raise _fail(str(error)) from error
    report = {"validation_accuracy": validation, **run_evaluation(embed, model, test, others)}
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    typer.echo(json.dumps(report, indent=2))


@app.command()
def train(folder: DataPath = DEFAULT_DATA, out: Path = DEFAULT_MODEL) -> None:
    """Fit on the training photos and save the model."""
    _writable(out)
    try:
        model, validation = _fit(folder, _embedder(folder))
    except data.DataError as error:
        raise _fail(str(error)) from error
    # Named only once it is complete, so stopping here leaves the model of last time.
    partial = out.with_name(out.name + ".part")
    joblib.dump(model, partial, compress=3)
    partial.replace(out)
    typer.echo(f"saved {out}, {validation:.1%} right on the validation photos")


def _photos_in(folder: Path) -> list[Path]:
    """Also in the folders below. Names with a dot in front are previews, not photos: Android keeps
    a folder of them, and a Mac adds one per photo to a memory card."""
    found = (f for f in folder.rglob("*") if f.suffix.lower() in PHOTO_ENDINGS and f.is_file())
    return sorted(f for f in found if not any(p[0] == "." for p in f.relative_to(folder).parts))


def _photo_files(paths: list[Path]) -> list[Path]:
    """The photos themselves, with every folder replaced by the photos in it."""
    files = []
    for path in paths:
        if not path.exists():
            raise _fail(f"{path} not found")
        if path.is_dir():
            inside = _photos_in(path)
            if not inside:
                raise _fail(f"no photos in {path}")
            files += inside
        else:
            files.append(path)
    return files


@dataclass(frozen=True)
class Result:
    """What `check` found in one photo. Without a diagnosis there is a reason."""

    photo: str
    diagnosis: str | None = None
    probability: float | None = None
    closest: str | None = None
    reason: str | None = None

    def __str__(self) -> str:
        if self.diagnosis:
            return f"{self.diagnosis} ({self.probability:.0%})"
        return f"Cannot tell. {self.reason}"


def _look(photo: Path, image: Image.Image, answer: Callable[[Image.Image], Answer]) -> Result:
    name, image = str(photo), without_frame(image)
    if issue := problem(image):
        return Result(name, reason=issue)
    found = answer(image)
    if not found.familiar:
        reason = "This does not look like the bean leaves the model has seen."
        return Result(name, reason=reason)
    label, probability = NAMES[found.label], round(found.probability, 4)
    if not found.certain:
        reason = f"Closest is {label} at {probability:.0%}."
        return Result(name, probability=probability, closest=label, reason=reason)
    return Result(name, diagnosis=label, probability=probability)


@app.command()
def check(
    photos: Annotated[
        list[Path], typer.Argument(help="Photos of one bean leaf each, or folders with photos")
    ],
    folder: DataPath = DEFAULT_DATA,
    model: Path = DEFAULT_MODEL,
    as_json: Annotated[
        bool, typer.Option("--json", help="One JSON object per photo and line, for a script")
    ] = False,
) -> None:
    """Name the disease on a leaf, or say why the photo cannot be used.

    Exits with 0 if every photo got a diagnosis, 1 if one did not, and 2 if one could not be read.
    """
    files = _photo_files(photos)
    if not model.exists():
        raise _fail(f"{model} not found. Run `leafcheck train` first.")

    @functools.cache
    def loaded() -> tuple[LeafModel, Embedder]:
        return _open_model(model), _embedder(folder)

    def answer(image: Image.Image) -> Answer:
        classifier, embed = loaded()
        return classifier.answer(embed([image]))[0]

    status = 0
    for photo in files:
        try:
            result = _look(photo, data.open_photo(photo), answer)
        except data.DataError as error:
            typer.echo(f"{photo}: {error}", err=True)
            status = 2
            if as_json:
                typer.echo(json.dumps(asdict(Result(str(photo), reason=str(error)))))
            continue
        if not result.diagnosis:
            status = max(status, 1)
        if as_json:
            typer.echo(json.dumps(asdict(result)))
        else:
            typer.echo(f"{photo}: {result}" if len(files) > 1 else str(result))
    if status:
        raise typer.Exit(status)


if __name__ == "__main__":
    app()
