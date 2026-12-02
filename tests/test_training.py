import json

import numpy as np
import pytest

from asl_translator.training import confusion_matrix, evaluate_static, stratified_split, train_static
from tests.synthetic import clip, observation, random_static_dataset


def test_stratified_split_keeps_every_class():
    """Rozdelenie dat zachova kazdu triedu v trenovacej casti a vacsinu aj vo validacnej."""
    y = np.array([0] * 10 + [1] * 3 + [2] * 1)
    tr, va = stratified_split(y, 0.2, np.random.default_rng(0))
    assert set(y[va]) == {0, 1} and set(y[tr]) == {0, 1, 2}
    assert len(set(tr) & set(va)) == 0 and len(tr) + len(va) == len(y)


def test_confusion_matrix():
    """Matica zamen spravne spocita dvojice (skutocny, predpovedany)."""
    cm = confusion_matrix(np.array([0, 0, 1, 2]), np.array([0, 1, 1, 2]), 3)
    assert cm.tolist() == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]


def test_static_model_learns_shapes(static_result, static_clf):
    """Model pismen sa nauci synteticke tvary pravej aj lavej ruky."""
    assert static_result.val_accuracy > 0.95
    assert static_clf.labels == ["A", "B", "L", "V", "Y"]
    assert static_clf.validation_accuracy == pytest.approx(static_result.val_accuracy)
    rng = np.random.default_rng(123)
    for shape in static_clf.labels:
        for hand in ("Right", "Left"):
            obs = observation(shape, rng, handedness=hand, center=(0.7, 0.5), size=0.15, noise=0.02)
            if hand == "Left":
                obs.points[:, 0] = 2 * obs.points[0, 0] - obs.points[:, 0]
            pred = static_clf.predict(obs.points, obs.handedness)
            assert pred.label == shape, (shape, hand, pred)
            assert len(pred.top) == 3 and pred.top[0][1] >= pred.top[1][1]


def test_metrics_file_written(static_result):
    """Po trenovani vznikne subor s metrikami a maticou zamen."""
    metrics = json.loads(static_result.model_path.with_suffix(".metrics.json").read_text(encoding="utf-8"))
    assert metrics["labels"] == static_result.labels
    assert len(metrics["confusion"]) == len(static_result.labels)


def test_dynamic_model_learns_trajectories(dynamic_result, dynamic_clf):
    """Pohybovy model rozlisi drahy J, Z a NONE."""
    assert dynamic_result.val_accuracy >= 0.9
    rng = np.random.default_rng(7)
    for kind in ("J", "Z", "NONE"):
        pts, hands = clip(kind, rng, frames=33)
        assert dynamic_clf.predict(list(zip(pts, hands))).label == kind


def test_needs_two_classes(tmp_path):
    """Trenovanie s jedinou triedou vyhodi chybu."""
    with pytest.raises(ValueError):
        train_static(random_static_dataset(shapes=("A",), per_class=10), tmp_path / "x.npz", verbose=False)


def test_evaluate_on_independent_data(static_result):
    """Vyhodnotenie na inych datach preskoci nezname triedy a zmeria presnost."""
    data = random_static_dataset(shapes=("A", "B", "L", "V", "Y", "W"), per_class=20, seed=99)
    report = evaluate_static(static_result.model_path, data, verbose=False)
    assert report["skipped_labels"] == ["W"] and report["samples"] == 100
    assert report["accuracy"] > 0.9 and report["top3_accuracy"] >= report["accuracy"]
