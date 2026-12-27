import pytest

from smallfry.train import lr_at

PEAK, WARMUP, TOTAL = 3e-3, 100, 1000  # the decay starts at step 800


def test_warmup_rises_to_the_peak():
    assert lr_at(0, PEAK, WARMUP, TOTAL) < 0.05 * PEAK
    assert lr_at(50, PEAK, WARMUP, TOTAL) < lr_at(99, PEAK, WARMUP, TOTAL)
    assert lr_at(WARMUP, PEAK, WARMUP, TOTAL) == pytest.approx(PEAK)


def test_flat_then_linear_decay_to_zero():
    assert lr_at(500, PEAK, WARMUP, TOTAL) == pytest.approx(PEAK)
    assert lr_at(800, PEAK, WARMUP, TOTAL) == pytest.approx(PEAK)
    assert lr_at(900, PEAK, WARMUP, TOTAL) == pytest.approx(PEAK / 2)
    assert lr_at(1000, PEAK, WARMUP, TOTAL) == pytest.approx(0.0, abs=1e-12)
