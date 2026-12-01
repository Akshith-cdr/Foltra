import importlib.util
import sys
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "detector_postprocess", Path(__file__).resolve().parents[1] / "src/detector/postprocess.py"
)
pp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = pp
_spec.loader.exec_module(pp)
D = pp.Detection


def test_containment_fraction():
    assert pp.containment((10, 10, 20, 20), (0, 0, 100, 100)) == 1.0
    assert pp.containment((90, 0, 110, 10), (0, 0, 100, 100)) == pytest.approx(0.5)
    assert pp.containment((200, 200, 210, 210), (0, 0, 100, 100)) == 0.0


def test_small_low_conf_box_inside_big_is_removed():
    big, small = D((0, 0, 100, 100), 0.9), D((10, 10, 30, 30), 0.6)
    kept, removed = pp.suppress_contained([small, big])
    assert kept == [big]
    assert removed == [(small, big)]


def test_big_low_conf_box_around_confident_small_is_removed():
    small, big = D((10, 10, 30, 30), 0.9), D((0, 0, 100, 100), 0.4)
    kept, removed = pp.suppress_contained([big, small])
    assert kept == [small]
    assert removed == [(big, small)]


def test_partial_overlap_below_threshold_keeps_both():
    a, b = D((0, 0, 100, 100), 0.9), D((60, 60, 160, 160), 0.8)
    kept, removed = pp.suppress_contained([a, b])
    assert set(kept) == {a, b} and removed == []


def test_separate_leaves_untouched():
    dets = [D((0, 0, 10, 10), 0.5), D((20, 0, 30, 10), 0.6), D((40, 0, 50, 10), 0.7)]
    kept, removed = pp.suppress_contained(dets)
    assert len(kept) == 3 and removed == []
