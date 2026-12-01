import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aggregate import aggregate, format_summary  # noqa: E402

T = 0.65  # Synthetic cutoff for the aggregation contract.


def leaf(label, p, i=0):
    return {"leaf_id": i, "label": label, "probability": p, "uncertain": p < T}


def test_buckets_and_totals():
    leaves = [
        leaf("Tomato___healthy", 0.95),
        leaf("Tomato___Early_blight", 0.90),
        leaf("Potato___Early_blight", 0.80),
        leaf("Tomato___Late_blight", 0.70),
        leaf("Tomato___Late_blight", 0.40),  # unclear
        leaf("Tomato___healthy", 0.30),  # unclear
    ]
    s = aggregate(leaves, T)
    assert (s["total_leaves"], s["healthy"], s["diseased"], s["unclear"]) == (6, 1, 3, 2)
    assert s["diseased_by_label"] == {"Early_blight": 2, "Late_blight": 1}
    assert "Diseased by disease:\n  Early_blight: 2" in format_summary(s)
    assert s["unclear_tentative_top1_NOT_COUNTED"] == {"Tomato___Late_blight": 1, "Tomato___healthy": 1}
    assert s["disease_share_of_confident_leaves"] == pytest.approx(0.75)
    assert s["disease_share_bounds_over_all_leaves"] == {"if_all_unclear_healthy": 0.5, "if_all_unclear_diseased": 0.8333}


def test_uncertain_never_counted_as_disease():
    s = aggregate([leaf("Potato___Late_blight", 0.5)], T)
    assert s["diseased"] == 0 and s["unclear"] == 1 and s["diseased_by_label"] == {}
    assert s["disease_share_of_confident_leaves"] is None


def test_threshold_boundary_is_confident():
    # classifier rule: uncertain iff probability < threshold
    s = aggregate([leaf("Apple___Apple_scab", T)], T)
    assert s["diseased"] == 1 and s["unclear"] == 0


def test_flag_disagreeing_with_threshold_raises():
    bad = {"leaf_id": 0, "label": "Apple___healthy", "probability": 0.9, "uncertain": True}
    with pytest.raises(ValueError):
        aggregate([bad], T)


def test_empty_image():
    s = aggregate([], T)
    assert s["total_leaves"] == 0 and s["disease_share_bounds_over_all_leaves"] is None
    assert "Leaves detected: 0" in format_summary(s)
