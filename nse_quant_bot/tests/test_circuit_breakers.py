from datetime import date

from nse_quant_bot.src.risk.circuit_breakers import CircuitBreakers
from nse_quant_bot.src.core.models import DailyState, RejectReason, ProfitStopMode
from nse_quant_bot.src.core.state_store import StateStore


def test_daily_profit_target_flatten_and_halt():
    cb = CircuitBreakers(daily_profit_target_pct=2.0, daily_max_loss_pct=1.5, profit_stop_mode=ProfitStopMode.FLATTEN_AND_HALT)
    state = DailyState(trading_date=date(2026, 1, 1), session_start_equity=500000)
    decision = cb.evaluate(state, equity_now=510500)  # +2.1%
    assert not decision.allow_new_entries
    assert decision.force_flatten
    assert decision.reason == RejectReason.HALTED_DAILY_PROFIT_TARGET


def test_daily_profit_target_block_new_and_trail():
    cb = CircuitBreakers(daily_profit_target_pct=2.0, daily_max_loss_pct=1.5, profit_stop_mode=ProfitStopMode.BLOCK_NEW_AND_TRAIL)
    state = DailyState(trading_date=date(2026, 1, 1), session_start_equity=500000)
    decision = cb.evaluate(state, equity_now=512000)
    assert not decision.allow_new_entries
    assert not decision.force_flatten
    assert decision.tighten_trailing
    assert decision.reason == RejectReason.HALTED_DAILY_PROFIT_TARGET


def test_daily_max_loss_kill_switch():
    cb = CircuitBreakers(daily_profit_target_pct=2.0, daily_max_loss_pct=1.5)
    state = DailyState(trading_date=date(2026, 1, 1), session_start_equity=500000)
    decision = cb.evaluate(state, equity_now=492000)  # -1.6%
    assert not decision.allow_new_entries
    assert decision.force_flatten
    assert decision.reason == RejectReason.HALTED_DAILY_MAX_LOSS


def test_state_store_crash_recovery_persists_halt(tmp_path):
    store = StateStore(tmp_path / "state.db")
    trading_date = date(2026, 1, 2)
    state = store.get_or_create_daily_state(trading_date, 500000)
    assert state.halted is False
    store.mark_halted(trading_date, RejectReason.HALTED_DAILY_MAX_LOSS, 500000)

    # simulate restart/new process
    store2 = StateStore(tmp_path / "state.db")
    loaded = store2.load_daily_state(trading_date)
    assert loaded is not None
    assert loaded.halted is True
    assert loaded.halt_reason == RejectReason.HALTED_DAILY_MAX_LOSS
