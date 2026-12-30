import hashlib

import numpy as np
import pytest
from typer.testing import CliRunner

from leafcheck import cli, data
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


def test_check_before_training_says_what_to_run(folder, tmp_path):
    result = check(draw_leaf("healthy", 1), folder, tmp_path / "none.joblib", tmp_path)
    assert result.exit_code == 2
    assert "leafcheck train" in result.output
