"""
Time-series transformation toolkit.

Every transform here is computed CAUSALLY (using only current and past
values), which is the property that matters most once these features feed
into a sliding-window forecaster -- a transform that peeks forward (e.g. a
centered rolling window) would leak future information into every training
example built from it.
"""
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, kpss


def log_returns(price: pd.Series) -> pd.Series:
    """log(P_t / P_{t-1}) -- the standard stationarity-inducing transform for
    price series; see the README for why this is preferred over raw price
    or simple percent returns for modeling purposes."""
    return np.log(price / price.shift(1))


def pct_returns(price: pd.Series) -> pd.Series:
    """(P_t - P_{t-1}) / P_{t-1} -- more directly interpretable than log
    returns but not additive across time and less well-behaved for large
    moves; offered as an alternative, not a default."""
    return price.pct_change()


def difference(series: pd.Series, order: int = 1) -> pd.Series:
    """d-th order differencing, in the ARIMA 'I(d)' sense. Included as an
    explicit, inspectable step (rather than folding differencing silently
    into ARIMA's internals) since 'how did you choose d' is a standard
    question and this makes the choice visible and testable via the ADF
    check below."""
    result = series.copy()
    for _ in range(order):
        result = result.diff()
    return result


def rolling_mean(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window).mean()


def rolling_std(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window).std()


def momentum(log_price: pd.Series, window: int) -> pd.Series:
    """log_price_t - log_price_{t-window}, i.e. cumulative log return over
    the trailing window -- a standard momentum/trend-following feature."""
    return log_price - log_price.shift(window)


def adf_test(series: pd.Series, significance: float = 0.05) -> dict:
    """
    Augmented Dickey-Fuller test for a unit root (non-stationarity).

    H0: the series has a unit root (is non-stationary).
    A p-value below `significance` rejects H0, i.e. provides evidence the
    series IS stationary.
    """
    clean = series.dropna()
    if len(clean) < 20:
        return {"statistic": None, "p_value": None, "is_stationary": None,
                "note": "Not enough data points for a meaningful ADF test."}
    result = adfuller(clean, autolag="AIC")
    return {
        "statistic": float(result[0]),
        "p_value": float(result[1]),
        "n_lags_used": int(result[2]),
        "n_observations": int(result[3]),
        "critical_values": {k: float(v) for k, v in result[4].items()},
        "is_stationary": bool(result[1] < significance),
    }


def kpss_test(series: pd.Series, significance: float = 0.05, regression: str = "c") -> dict:
    """
    KPSS test for level (or trend) stationarity.

    H0: the series is stationary around a constant level (regression='c')
        or around a deterministic trend (regression='ct').
    A p-value below `significance` rejects H0, i.e. evidence AGAINST
    stationarity. This is the opposite null of ADF; the pair is used together.
    """
    clean = series.dropna()
    if len(clean) < 20:
        return {"statistic": None, "p_value": None, "is_stationary": None,
                "note": "Not enough data points for a meaningful KPSS test."}
    try:
        stat, p_value, lags, crit = kpss(clean, regression=regression, nlags="auto")
    except Exception as exc:
        return {"statistic": None, "p_value": None, "is_stationary": None,
                "note": f"KPSS test failed: {exc}"}
    # statsmodels may return p clipped to [0.01, 0.1] for KPSS
    p_value = float(p_value)
    return {
        "statistic": float(stat),
        "p_value": p_value,
        "n_lags_used": int(lags),
        "critical_values": {k: float(v) for k, v in crit.items()},
        "regression": regression,
        "is_stationary": bool(p_value >= significance),
    }


def stationarity_verdict(adf_result: dict, kpss_result: dict, significance: float = 0.05) -> dict:
    """
    Combine ADF and KPSS into a short label used by the UI.

    ADF rejects unit root  => evidence of stationarity
    KPSS fails to reject   => evidence consistent with stationarity
    """
    adf_ok = adf_result.get("is_stationary")
    kpss_ok = kpss_result.get("is_stationary")
    if adf_ok is None and kpss_ok is None:
        return {"label": "unavailable", "adf_stationary": None, "kpss_stationary": None}

    if adf_ok is True and kpss_ok is True:
        label = "stationary"
    elif adf_ok is False and kpss_ok is False:
        label = "non_stationary"
    elif adf_ok is True and kpss_ok is False:
        label = "mixed"  # ADF says stationary, KPSS disagrees
    elif adf_ok is False and kpss_ok is True:
        label = "mixed"  # KPSS ok, ADF does not reject unit root
    elif adf_ok is True:
        label = "adf_only_stationary"
    elif kpss_ok is True:
        label = "kpss_only_stationary"
    else:
        label = "non_stationary"

    return {
        "label": label,
        "adf_stationary": adf_ok,
        "kpss_stationary": kpss_ok,
        "significance": significance,
    }


def decompose(series: pd.Series, period: int, model: str = "additive") -> dict:
    """
    Classical seasonal decomposition into trend + seasonal + residual
    components (statsmodels' moving-average-based implementation).

    `period` must be chosen from domain knowledge (e.g. 12 for monthly data
    with an annual cycle, 5 for daily trading-week data) -- it is not
    inferred automatically, and this is stated explicitly since an
    incorrectly chosen period silently produces a meaningless decomposition
    rather than an error.
    """
    clean = series.dropna()
    if len(clean) < period * 2:
        return None
    result = seasonal_decompose(clean, model=model, period=period, extrapolate_trend="freq")
    return {
        "trend": result.trend,
        "seasonal": result.seasonal,
        "resid": result.resid,
        "observed": result.observed,
    }


def build_feature_frame(df: pd.DataFrame, target_transform: str,
                         extra_features: list, diff_order: int = 0) -> pd.DataFrame:
    """
    Assembles the full feature table used for modeling, from a raw OHLCV
    DataFrame and a set of user-selected transformation choices.

    `target_transform` in {"log_return", "pct_return"} determines the
    prediction target (see the model's TARGET_COL). `extra_features` is a
    subset of {"rolling_mean_3", "rolling_mean_12", "rolling_vol_3",
    "rolling_vol_12", "momentum_12"}. `diff_order` applies additional
    differencing on top of the target transform, for demonstrating/ADF-
    testing higher-order integration if the base transform is not already
    stationary.
    """
    out = pd.DataFrame({"Date": df["Date"]})
    log_price = np.log(df["Close"])

    if target_transform == "log_return":
        target = log_returns(df["Close"])
    elif target_transform == "pct_return":
        target = pct_returns(df["Close"])
    else:
        raise ValueError(f"Unknown target_transform: {target_transform}")

    if diff_order > 0:
        target = difference(target, order=diff_order)

    out["target"] = target

    feature_builders = {
        "rolling_mean_3": lambda: rolling_mean(target, 3),
        "rolling_mean_12": lambda: rolling_mean(target, 12),
        "rolling_vol_3": lambda: rolling_std(target, 3),
        "rolling_vol_12": lambda: rolling_std(target, 12),
        "momentum_12": lambda: momentum(log_price, 12),
    }
    feature_cols = ["target"]
    for name in extra_features:
        if name in feature_builders:
            out[name] = feature_builders[name]()
            feature_cols.append(name)

    out = out.dropna().reset_index(drop=True)
    return out, feature_cols
