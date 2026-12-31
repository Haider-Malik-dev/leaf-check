import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from typer.testing import CliRunner

from leafcheck import cli, data
from leafcheck.model import Answer
from tests import conftest
from tests.conftest import colour_embedder, draw_leaf

runner = CliRunner()


@pytest.fixture
def model(folder, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "Embedder", lambda path: colour_embedder)
    monkeypatch.setattr(cli, "LeafModel", lambda: _model())
    path = tmp_path / "model.joblib"
    result = runner.invoke(cli.app, ["train", "--data", str(folder), "--out", str(path)])
    assert result.exit_code == 0, result.output
    return path


def _model():
    from leafcheck.model import LeafModel

    return LeafModel(alpha=0.001)


def check(image, folder, model, tmp_path):
    path = tmp_path / "leaf.png"
    image.save(path)
    return runner.invoke(
        cli.app, ["check", str(path), "--data", str(folder), "--model", str(model)]
    )


def test_a_clear_photo_gets_a_name(folder, model, tmp_path):
    result = check(draw_leaf("bean_rust", 5), folder, model, tmp_path)
    assert result.exit_code == 0, result.output
    assert result.output.startswith("bean rust (")


def test_a_small_photo_gets_advice_and_a_failing_exit_code(folder, model, tmp_path):
    result = check(draw_leaf("bean_rust", 5).resize((64, 64)), folder, model, tmp_path)
    assert result.exit_code == 1
    assert "Cannot tell. The photo is too small" in result.output


def test_stopping_while_the_vectors_are_saved_does_no_harm(tmp_path, monkeypatch):
    conftest.make_zip(tmp_path / "train.zip", 1, 0)

    def stop(file, **arrays):
        file.write(b"half a file")
        raise KeyboardInterrupt

    monkeypatch.setattr(np, "savez_compressed", stop)
    with pytest.raises(KeyboardInterrupt):
        cli._vectors(tmp_path, "train", colour_embedder)
    monkeypatch.undo()
    first, labels = cli._vectors(tmp_path, "train", colour_embedder)
    again, _ = cli._vectors(tmp_path, "train", None)  # from the file, so no model is needed
    np.testing.assert_array_equal(first, again)
    assert sorted(labels) == data.LABELS


def test_a_failed_download_says_how_to_go_on(tmp_path, monkeypatch):
    good = tmp_path / "good"
    good.write_bytes(b"photos")
    files = {
        "train.zip": (good.as_uri(), hashlib.sha256(b"photos").hexdigest()),
        "test.zip": ((tmp_path / "gone").as_uri(), "0" * 64),
    }
    monkeypatch.setattr(data, "FILES", files)
    result = runner.invoke(cli.app, ["download", "--data", str(tmp_path / "data")])
    assert result.exit_code == 2
    assert "download failed: " in result.stderr
    assert "finished files are kept" in result.stderr
    assert [path.name for path in (tmp_path / "data").iterdir()] == ["train.zip"]


@pytest.fixture
def field(tmp_path):
    """A folder as it comes off a phone: good, small and broken photos, and something else."""
    path = tmp_path / "field"
    path.mkdir()
    draw_leaf("bean_rust", 5).save(path / "a.PNG")
    draw_leaf("healthy", 6).resize((64, 64)).save(path / "b.png")
    (path / "c.jpg").write_text("not a photo")
    draw_leaf("healthy", 7).save(path / "d.png")
    (path / "notes.txt").write_text("row 4")
    return path


def test_a_folder_gets_one_line_per_photo(field, folder, model):
    args = ["check", str(field), "--data", str(folder), "--model", str(model)]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 2  # one photo could not be read, and the rest were still checked
    rust, small, healthy = result.stdout.splitlines()
    assert rust.startswith(f"{field / 'a.PNG'}: bean rust (")
    assert small.startswith(f"{field / 'b.png'}: Cannot tell. The photo is too small")
    assert healthy.startswith(f"{field / 'd.png'}: healthy leaf (")
    assert result.stderr == f"{field / 'c.jpg'}: not a readable image\n"


def test_json_has_the_same_answers_and_a_reason_for_the_rest(field, folder, model):
    args = ["check", str(field), "--json", "--data", str(folder), "--model", str(model)]
    result = runner.invoke(cli.app, args)
    found = [json.loads(line) for line in result.stdout.splitlines()]
    assert [r["diagnosis"] for r in found] == ["bean rust", None, None, "healthy leaf"]
    assert [r["reason"] is None for r in found] == [True, False, False, True]
    assert 0.7 <= found[0]["probability"] <= 1
    (field / "c.jpg").unlink()
    assert runner.invoke(cli.app, args).exit_code == 1


def test_an_uncertain_answer_names_the_closest(tmp_path):
    image = draw_leaf("bean_rust", 5)
    result = cli._look(tmp_path, image, lambda _: Answer("bean_rust", 0.55, 0.9, True))
    assert result.diagnosis is None
    assert (result.closest, result.probability) == ("bean rust", 0.55)
    assert str(result) == "Cannot tell. Closest is bean rust at 55%."
    unknown = cli._look(tmp_path, image, lambda _: Answer("bean_rust", 0.99, 0.1, False))
    assert unknown.closest is None


def test_photos_in_folders_below_are_found_and_previews_are_not(tmp_path):
    names = ["b.jpg", "a/day 1/c.JPG", "a/chat.jfif", "a/phone.heif"]
    previews = [".thumbnails/b.jpg", "a/._c.jpg", "a/notes.txt"]
    for name in names + previews:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    (tmp_path / "album.jpg").mkdir()
    assert cli._photo_files([tmp_path]) == sorted(tmp_path / name for name in names)


def test_a_folder_without_photos_is_refused(tmp_path, folder, model):
    args = ["check", str(tmp_path / "none"), "--model", str(model)]
    (tmp_path / "none").mkdir()
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 2
    assert "no photos in" in result.stderr


def test_any_file_name_can_be_printed_into_a_windows_pipe(tmp_path):
    names = ["\u067e\u062a\u06cc.png", "leaf.png"]
    for name in names:
        draw_leaf("healthy", 1).resize((64, 64)).save(tmp_path / name)
    done = subprocess.run(
        [sys.executable, "-m", "leafcheck.cli", "check", str(tmp_path), "--model", str(tmp_path)],
        capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"},
    )
    assert done.returncode == 1, done.stderr.decode()
    assert names[0] in done.stdout.decode("utf-8")


def test_check_before_training_says_what_to_run(folder, tmp_path):
    result = check(draw_leaf("healthy", 1), folder, tmp_path / "none.joblib", tmp_path)
    assert result.exit_code == 2
    assert "leafcheck train" in result.output
