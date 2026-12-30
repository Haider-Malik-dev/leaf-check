"""Command line interface."""

from __future__ import annotations

import json
from http.client import HTTPException
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np
import typer

from leafcheck import data
from leafcheck.embed import Embedder
from leafcheck.evaluate import evaluate as run_evaluation
from leafcheck.model import LeafModel
from leafcheck.quality import problem

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)

DataPath = Annotated[Path, typer.Option("--data", help="Folder written by `leafcheck download`")]
DEFAULT_DATA = Path("data")
DEFAULT_MODEL = Path("models/leafcheck.joblib")

NAMES = {
    "angular_leaf_spot": "angular leaf spot",
    "bean_rust": "bean rust",
    "healthy": "healthy leaf",
}


def _fail(message: str) -> typer.Exit:
    typer.echo(message, err=True)
    return typer.Exit(2)


def _embedder(folder: Path) -> Embedder:
    path = folder / "dinov2-small.onnx"
    if not path.exists():
        raise _fail(f"{path} not found. Run `leafcheck download` first.")
    return Embedder(path)


def _vectors(folder: Path, split: str, embed: Embedder) -> tuple[np.ndarray, list[str]]:
    """Embeddings of one split, kept on disk because they take minutes to compute."""
    cache = folder / f"{split}.npz"
    if cache.exists():
        stored = np.load(cache)
        return stored["vectors"], stored["labels"].tolist()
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
    embed = _embedder(folder)
    try:
        model, validation = _fit(folder, embed)
        test = list(data.photos(folder / "test.zip"))
        others = list(data.photos(folder / "other_plants.zip"))
    except data.DataError as error:
        raise _fail(str(error)) from error
    report = {"validation_accuracy": validation, **run_evaluation(embed, model, test, others)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    typer.echo(json.dumps(report, indent=2))


@app.command()
def train(folder: DataPath = DEFAULT_DATA, out: Path = DEFAULT_MODEL) -> None:
    """Fit on the training photos and save the model."""
    try:
        model, validation = _fit(folder, _embedder(folder))
    except data.DataError as error:
        raise _fail(str(error)) from error
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out, compress=3)
    typer.echo(f"saved {out}, {validation:.1%} right on the validation photos")


@app.command()
def check(
    photo: Annotated[Path, typer.Argument(help="Photo of one bean leaf")],
    folder: DataPath = DEFAULT_DATA,
    model: Path = DEFAULT_MODEL,
) -> None:
    """Name the disease on one leaf, or say why the photo cannot be used."""
    if not photo.exists():
        raise _fail(f"{photo} not found")
    if not model.exists():
        raise _fail(f"{model} not found. Run `leafcheck train` first.")
    try:
        image = data.open_photo(photo)
    except data.DataError as error:
        raise _fail(f"{photo}: {error}") from error
    if issue := problem(image):
        typer.echo(f"Cannot tell. {issue}")
        raise typer.Exit(1)
    answer = joblib.load(model).answer(_embedder(folder)([image]))[0]
    if not answer.familiar:
        typer.echo("Cannot tell. This does not look like the bean leaves the model has seen.")
        raise typer.Exit(1)
    if not answer.certain:
        typer.echo(f"Cannot tell. Closest is {NAMES[answer.label]} at {answer.probability:.0%}.")
        raise typer.Exit(1)
    typer.echo(f"{NAMES[answer.label]} ({answer.probability:.0%})")


if __name__ == "__main__":
    app()
