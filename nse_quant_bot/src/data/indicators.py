from __future__ import annotations

import numpy as np
import pandas as pd


def _series(df: pd.DataFrame, col: str = "close") -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce")


def sma(s: pd.Series, period: int) -> pd.Series:
    return s.rolling(period, min_periods=period).mean()


def ema(s: pd.Series, period: int) -> pd.Series:
    return s.ewm(span=period, adjust=False, min_periods=period).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    return out.fillna(50.0)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    fast_ema = ema(close, fast)
    slow_ema = ema(close, slow)
    line = fast_ema - slow_ema
    sig = ema(line, signal)
    hist = line - sig
    return pd.DataFrame({"macd": line, "macd_signal": sig, "macd_hist": hist})


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (df["high"] - df["low"]).abs(),
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tr = true_range(df)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def bollinger(close: pd.Series, period: int = 20, std_mult: float = 2.0) -> pd.DataFrame:
    mid = sma(close, period)
    std = close.rolling(period, min_periods=period).std(ddof=0)
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    width = (upper - lower) / mid.replace(0, np.nan)
    pct_b = (close - lower) / (upper - lower).replace(0, np.nan)
    return pd.DataFrame({"bb_mid": mid, "bb_upper": upper, "bb_lower": lower, "bb_width": width, "bb_pct_b": pct_b})


def adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    high = df["high"]
    low = df["low"]
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr = true_range(df)
    atr_ = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr_.replace(0, np.nan)
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr_.replace(0, np.nan)
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0.0)
    adx_val = dx.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return pd.DataFrame({"plus_di": plus_di, "minus_di": minus_di, "adx": adx_val})


def vwap(df: pd.DataFrame) -> pd.Series:
    # Intraday VWAP; if no session grouping available, cumulative.
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = tp * df["volume"]
    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"])
        groups = ts.dt.date
        cum_pv = pv.groupby(groups).cumsum()
        cum_v = df["volume"].groupby(groups).cumsum()
        return cum_pv / cum_v.replace(0, np.nan)
    return pv.cumsum() / df["volume"].replace(0, np.nan).cumsum()


def obv(df: pd.DataFrame) -> pd.Series:
    direction = np.sign(df["close"].diff().fillna(0.0))
    return (direction * df["volume"]).cumsum()


def zscore(close: pd.Series, period: int = 20) -> pd.Series:
    mean = close.rolling(period, min_periods=period).mean()
    std = close.rolling(period, min_periods=period).std(ddof=0)
    return (close - mean) / std.replace(0, np.nan)


def supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> pd.DataFrame:
    hl2 = (df["high"] + df["low"]) / 2.0
    atr_val = atr(df, period)
    upperband = hl2 + multiplier * atr_val
    lowerband = hl2 - multiplier * atr_val

    final_upper = upperband.copy()
    final_lower = lowerband.copy()
    for i in range(1, len(df)):
        if not np.isnan(upperband.iat[i - 1]):
            final_upper.iat[i] = (
                upperband.iat[i]
                if (upperband.iat[i] < final_upper.iat[i - 1]) or (df["close"].iat[i - 1] > final_upper.iat[i - 1])
                else final_upper.iat[i - 1]
            )
            final_lower.iat[i] = (
                lowerband.iat[i]
                if (lowerband.iat[i] > final_lower.iat[i - 1]) or (df["close"].iat[i - 1] < final_lower.iat[i - 1])
                else final_lower.iat[i - 1]
            )

    st = pd.Series(np.nan, index=df.index)
    direction = pd.Series(1, index=df.index)  # 1 up, -1 down
    for i in range(1, len(df)):
        prev_st = st.iat[i - 1]
        if np.isnan(prev_st):
            st.iat[i] = final_lower.iat[i]
            direction.iat[i] = 1
            continue
        if prev_st == final_upper.iat[i - 1]:
            if df["close"].iat[i] <= final_upper.iat[i]:
                st.iat[i] = final_upper.iat[i]
                direction.iat[i] = -1
            else:
                st.iat[i] = final_lower.iat[i]
                direction.iat[i] = 1
        else:
            if df["close"].iat[i] >= final_lower.iat[i]:
                st.iat[i] = final_lower.iat[i]
                direction.iat[i] = 1
            else:
                st.iat[i] = final_upper.iat[i]
                direction.iat[i] = -1
    return pd.DataFrame({"supertrend": st, "supertrend_dir": direction, "supertrend_upper": final_upper, "supertrend_lower": final_lower})


def relative_strength(stock_close: pd.Series, benchmark_close: pd.Series, period: int = 20) -> pd.Series:
    # Ratio of stock return to benchmark return over lookback; > 0 means outperformance
    s_ret = stock_close.pct_change(period)
    b_ret = benchmark_close.pct_change(period)
    return (s_ret - b_ret).fillna(0.0)


def add_core_indicators(df: pd.DataFrame, benchmark_close: pd.Series | None = None) -> pd.DataFrame:
    out = df.copy()
    # Make idempotent: drop indicator columns if they already exist (strategies may re-call).
    indicator_cols = {
        "ema_9", "ema_21", "ema_50", "sma_20", "rsi_14", "macd", "macd_signal", "macd_hist",
        "bb_mid", "bb_upper", "bb_lower", "bb_width", "bb_pct_b", "atr_14",
        "plus_di", "minus_di", "adx", "supertrend", "supertrend_dir", "supertrend_upper",
        "supertrend_lower", "vwap", "obv", "zscore_20", "volume_sma_20", "volume_surge", "rs_vs_benchmark",
    }
    dupes = [c for c in out.columns if out.columns.tolist().count(c) > 1]
    if dupes:
        out = out.loc[:, ~out.columns.duplicated()].copy()
    existing = [c for c in out.columns if c in indicator_cols]
    if existing:
        out = out.drop(columns=existing)

    close = _series(out, "close")
    out["ema_9"] = ema(close, 9)
    out["ema_21"] = ema(close, 21)
    out["ema_50"] = ema(close, 50)
    out["sma_20"] = sma(close, 20)
    out["rsi_14"] = rsi(close, 14)
    macd_df = macd(close)
    out = pd.concat([out, macd_df], axis=1)
    bb = bollinger(close, 20, 2.0)
    out = pd.concat([out, bb], axis=1)
    out["atr_14"] = atr(out, 14)
    adx_df = adx(out, 14)
    out = pd.concat([out, adx_df], axis=1)
    st = supertrend(out, period=10, multiplier=3.0)
    out = pd.concat([out, st], axis=1)
    out["vwap"] = vwap(out)
    out["obv"] = obv(out)
    out["zscore_20"] = zscore(close, 20)
    out["volume_sma_20"] = sma(_series(out, "volume"), 20)
    out["volume_surge"] = out["volume"] / out["volume_sma_20"].replace(0, np.nan)
    if benchmark_close is not None:
        bench = pd.Series(benchmark_close)
        bench = bench.reindex(close.index).ffill().bfill()
        out["rs_vs_benchmark"] = relative_strength(close, bench, 20)
    else:
        out["rs_vs_benchmark"] = 0.0
    return out
