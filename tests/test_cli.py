import pytest
from typer.testing import CliRunner

from leafcheck import cli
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


def test_check_before_training_says_what_to_run(folder, tmp_path):
    result = check(draw_leaf("healthy", 1), folder, tmp_path / "none.joblib", tmp_path)
    assert result.exit_code == 2
    assert "leafcheck train" in result.output
