"""
tests/test_bands.py

The horizon bands have one definition, config/models.yaml `bands` (review fix C8, 2026-12-10): every module that
uses bands or the 548-day horizon reads it from there.
"""

from data.io import bands, horizon_days
from data.feature_engineering import f4_seasonal_profiles as f4
from evaluation import live
from modelling import forecast_report, m0_seasonal_naive, m1_mstl_ets, m2_arima_fourier


def test_the_agreed_bands_are_in_the_config():
    assert bands() == {"near": [1, 28], "mid": [29, 364], "far": [365, 548]}
    assert horizon_days() == 548


def test_every_module_reads_the_bands_from_the_config():
    assert {b: off for b, (off, _) in f4.BANDS.items()} == {b: hi for b, (_, hi) in bands().items()}
    assert m0_seasonal_naive.MAX_H == m1_mstl_ets.MAX_H == m2_arima_fourier.MAX_H == horizon_days()
    assert live.BANDS == list(forecast_report.BANDS) == list(bands())
    assert forecast_report.band_text() == ("Near = 1-28 days ahead (most reliable), Mid = 29-364, "
                                           "Far = 365-548 (least reliable)")
