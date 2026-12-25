import numpy as np
import pandas as pd
import pytest

from runform.ml.gait_ordinal import evaluate_future, features, metrics, partition, probabilities


def test_mapping_unions_recordings_and_people():
    keys = list("abcdefghij")
    mapping = pd.DataFrame(dict(candidate_group=keys, recording_id=list("aabcdefghi"),
                                participant_id=["P", "", "P"]+[""]*7, evidence=["author"]*10))
    links, scope = partition(keys, mapping)
    assert links["a"] == links["b"] == links["c"]
    assert scope == "recording-only"
    assert partition(keys, mapping)[0] == links
    assert set(v[1] for v in links.values()) == {"train", "validation", "test"}
    assert all(v[1] == "unassigned" for v in partition(keys)[0].values())
    with pytest.raises(ValueError):
        partition(keys, mapping.iloc[:-1])


def test_metrics_known_values():
    result = metrics([0, 1, 2], [0, 2, 1])
    assert result["ordinal_mae"] == pytest.approx(2/3)
    assert result["quadratic_weighted_kappa"] == pytest.approx(.5)
    assert metrics([2, 2], [2, 2])["quadratic_weighted_kappa"] is None
    with pytest.raises(ValueError):
        metrics([10], [0])


def test_probabilities_and_invariant_features():
    x = np.ones((3, 2))
    p = probabilities(np.r_[np.zeros(2), -4., np.zeros(8)], x)
    assert p.shape == (3, 10)
    assert (p >= 0).all()
    np.testing.assert_allclose(p.sum(1), 1)
    points = np.random.default_rng(42).normal(size=(7, 16, 4))
    mirror = points.copy()
    mirror[:, :, 0] *= -1
    np.testing.assert_allclose(features(points), features(mirror[:, np.arange(16)^1]))
    with pytest.raises(ValueError):
        features(np.zeros((7, 16, 4)))


def test_training_blocked_without_confirmations():
    with pytest.raises(ValueError, match="prerequisites"):
        evaluate_future(pd.DataFrame(), confirmations={})
