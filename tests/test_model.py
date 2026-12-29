import json

import numpy as np
import pytest

from leafcheck.data import LABELS, photos
from leafcheck.evaluate import evaluate, score, sick_called_healthy
from leafcheck.model import Answer, LeafModel
from tests.conftest import colour_embedder


@pytest.fixture(scope="module")
def model(folder):
    train, held_out = (list(photos(folder / f"{s}.zip")) for s in ("train", "validation"))
    vectors = colour_embedder([p.image for p in train])
    fitted = LeafModel(alpha=0.001).fit(vectors, [p.label for p in train])
    return fitted.set_limit(colour_embedder([p.image for p in held_out]))


def test_unfamiliar_photos_are_refused_even_when_the_classifier_is_sure(model, folder):
    foreign = colour_embedder([p.image for p in photos(folder / "other_plants.zip")])
    answers = model.answer(foreign)
    assert not any(a.familiar or a.certain for a in answers)


def test_probability_below_the_limit_is_not_certain():
    assert not Answer("healthy", 0.69, 0.9, True).certain
    assert Answer("healthy", 0.70, 0.9, True).certain
    assert not Answer("healthy", 0.99, 0.1, False).certain


def test_score_counts_only_diagnoses_that_were_shown():
    sure, unsure = Answer("healthy", 0.9, 1, True), Answer("healthy", 0.4, 1, True)
    result = score(
        ["healthy", "bean_rust", "bean_rust"], [sure, unsure, sure], [None, None, "dark"]
    )
    assert result["answered"] == pytest.approx(1 / 3)
    assert result["accuracy_when_answered"] == 1.0
    assert result["wrong_diagnoses_shown"] == 0


def test_nothing_shown_has_no_accuracy():
    result = score(["healthy"], [Answer("healthy", 0.1, 1, True)], [None])
    assert result["accuracy_when_answered"] is None


def test_sick_called_healthy():
    healthy = Answer("healthy", 0.9, 1, True)
    assert sick_called_healthy(["bean_rust", "healthy"], [healthy, healthy]) == 1


def test_full_report(model, folder):
    test, others = (list(photos(folder / f"{s}.zip")) for s in ("test", "other_plants"))
    report = json.loads(json.dumps(evaluate(colour_embedder, model, test, others)))
    assert np.sum(report["confusion"]["rows_are_actual"]) == len(test) == 5 * len(LABELS)
    assert report["damage"]["none"]["accuracy_if_always_answering"] == 1.0
    assert report["damage"]["badly out of focus"]["answered"] == 0
    assert report["other_plants"]["refused"] == 1.0
