import pytest
from src.predict import predict_yield

def test_optimal_grow_conditions():
    pred = predict_yield(22.0, 88.0, 920.0)
    assert isinstance(pred, float)
    assert 10.0 <= pred <= 30.0

def test_extreme_scenarios_no_crash():
    dry_spell = predict_yield(28.0, 62.0, 800.0)
    high_co2 = predict_yield(24.0, 90.0, 1450.0)
    cold_snap = predict_yield(14.0, 75.0, 600.0)
    assert all(isinstance(val, float) and val > 0 for val in [dry_spell, high_co2, cold_snap])