import pytest

from src.options import calculate_expiry_payoff


def test_long_call_expiration_payoff_uses_explicit_premium_assumption():
    result = calculate_expiry_payoff(
        spot=100,
        legs=[{"kind": "call", "side": "long", "strike": 100, "premium": 10}],
    )
    at_90 = min(result["points"], key=lambda point: abs(point["underlying_at_expiry"] - 90))
    at_110 = min(result["points"], key=lambda point: abs(point["underlying_at_expiry"] - 110))
    assert at_90["profit_loss_points"] == pytest.approx(-10)
    assert at_110["profit_loss_points"] == pytest.approx(0)
    assert result["status"] == "simulated"
    assert result["source"].startswith("user-entered")
    assert result["best_case_within_displayed_range"] == pytest.approx(10)


def test_vertical_spread_payoff_and_break_even():
    result = calculate_expiry_payoff(
        spot=100,
        legs=[
            {"kind": "call", "side": "long", "strike": 100, "premium": 8},
            {"kind": "call", "side": "short", "strike": 110, "premium": 3},
        ],
    )
    assert result["worst_case_within_displayed_range"] == pytest.approx(-5)
    assert result["best_case_within_displayed_range"] == pytest.approx(5)
    assert result["break_even_within_displayed_range"] == pytest.approx([105])


def test_zero_premium_flat_payoff_reports_breakeven_region_once():
    result = calculate_expiry_payoff(
        spot=100,
        legs=[{"kind": "call", "side": "long", "strike": 100, "premium": 0}],
    )
    assert result["break_even_within_displayed_range"] == []
    assert result["break_even_regions"] == [{"lower": 80.0, "upper": 100.0}]


@pytest.mark.parametrize(
    "spot,legs,match",
    [
        (0, [{"kind": "call", "side": "long", "strike": 100, "premium": 2}], "Spot"),
        (100, [{"kind": "future", "side": "long", "strike": 100, "premium": 2}], "kind"),
        (100, [{"kind": "put", "side": "short", "strike": 100, "premium": -1}], "premium"),
    ],
)
def test_payoff_rejects_invalid_assumptions(spot, legs, match):
    with pytest.raises(ValueError, match=match):
        calculate_expiry_payoff(spot, legs)
