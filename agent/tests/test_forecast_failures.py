"""What the agent does when every model call fails.

The forecast runs several LLM calls and aggregates them. If all of them fail
(a provider outage, a bad key, rate limits), the old code returned a plain 0.5,
which is indistinguishable from a real "coin flip" view. That 0.5 then flowed
into sizing and could open a bet on a market the model never actually saw.

Expected behaviour: a total failure is an abstention, not a forecast. Anchor to
the market price and signal no gap, so the action stage places no bet.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from ai_prophet.trade.agent.stages.base import StageResult
from ai_prophet.trade.core.tick_context import CandidateMarket, TickContext

from agent.settings import CalibrationConfig, RiskConfig, TradingConstraints
from agent.stages.calibrated_forecast import CalibratedForecastStage, TICK_FORECAST_EXTRAS
from agent.stages.risk_action import RiskAwareActionStage


class _AlwaysFailsLLM:
    """Stand-in LLM client whose every call raises, like a provider outage."""

    def generate_json(self, *args, **kwargs):
        raise RuntimeError("provider down")


@pytest.fixture(autouse=True)
def _clear_forecast_extras():
    # TICK_FORECAST_EXTRAS is a module-level sidecar the forecast stage writes
    # and the action stage reads. Clear it around each test so entries written
    # here never leak into other tests.
    TICK_FORECAST_EXTRAS.clear()
    yield
    TICK_FORECAST_EXTRAS.clear()


def _stage() -> CalibratedForecastStage:
    return CalibratedForecastStage(llm_client=_AlwaysFailsLLM(), calibration=CalibrationConfig())


def make_market(market_id: str = "M1", *, yes_bid: float = 0.48, yes_ask: float = 0.52) -> CandidateMarket:
    yes_mark = (yes_bid + yes_ask) / 2.0
    return CandidateMarket(
        market_id=market_id,
        question="Q",
        description=None,
        resolution_time=datetime.now(timezone.utc) + timedelta(days=10),
        yes_bid=yes_bid,
        yes_ask=yes_ask,
        yes_mark=yes_mark,
        no_bid=1.0 - yes_ask,
        no_ask=1.0 - yes_bid,
        no_mark=1.0 - yes_mark,
        volume_24h=5000.0,
        quote_ts=datetime.now(timezone.utc),
    )


def _tick_boundary(minutes: int = 15) -> datetime:
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    return now.replace(minute=(now.minute // minutes) * minutes)


def make_tick(candidates: list[CandidateMarket]) -> TickContext:
    t = _tick_boundary()
    return TickContext(
        run_id="test:0",
        tick_ts=t,
        data_asof_ts=t,
        candidate_set_id="cs",
        submission_deadline=t + timedelta(minutes=9),
        server_now=t,
        candidates=tuple(candidates),
        cash=Decimal("10000"),
        equity=Decimal("10000"),
        total_pnl=Decimal("0"),
        positions=(),
        total_fills=50,
    )


def test_ensemble_abstains_when_every_sample_fails():
    # The root cause: a total model outage must not look like a confident 0.5.
    p_model, conf_model, llm_var = _stage()._ensemble_samples([], "M1", n=5)
    assert p_model is None
    assert conf_model == 0.0
    assert llm_var == 0.0


def test_forecast_anchors_to_market_and_signals_no_gap_on_total_failure():
    stage = _stage()
    market = make_market("M1", yes_bid=0.48, yes_ask=0.52)  # mid 0.50
    tick = make_tick([market])
    TICK_FORECAST_EXTRAS.pop("M1", None)

    result = stage._generate_forecast("M1", {"summary": "s"}, tick)

    assert result["p_yes"] == pytest.approx(0.50)
    assert TICK_FORECAST_EXTRAS["M1"]["raw_gap"] == 0.0


def test_action_places_no_bet_after_a_total_failure():
    stage = _stage()
    market = make_market("M1")
    tick = make_tick([market])
    TICK_FORECAST_EXTRAS.pop("M1", None)
    forecast = stage._generate_forecast("M1", {"summary": "s"}, tick)

    action = RiskAwareActionStage(
        llm_client=None, constraints=TradingConstraints(), risk=RiskConfig()
    )
    prev = {
        "forecast": StageResult(
            stage_name="forecast", success=True, data={"forecasts": {"M1": forecast}}
        )
    }
    out = action.execute(tick, prev)
    assert out.data["intents"] == []
