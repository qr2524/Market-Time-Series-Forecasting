"""
Interactive real-market-data forecasting app.
Run with: streamlit run app/streamlit_app.py

Requires outbound access to Yahoo Finance at runtime (live yfinance fetch;
no bundled dataset).
"""
import hashlib
import json
import os
import sys
import time
from datetime import date, timedelta
from math import comb

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config
from src.data_loader import fetch_ticker_data, TickerDataError
from src.transforms import (
    build_feature_frame, adf_test, kpss_test, stationarity_verdict, decompose,
)
from src.dataset import ChronologicalWindowData
from src.evaluate import regression_metrics, arima_walk_forward, backtest

st.set_page_config(
    page_title="Market Time-Series Forecasting",
    layout="wide",
    initial_sidebar_state="expanded",
)

ANNUALIZATION_FACTOR = {"1d": 252, "1wk": 52, "1mo": 12}
PLOTLY_LAYOUT = dict(margin=dict(l=40, r=20, t=50, b=40), height=420)

# Symbol → plain-language definition (shown under equations)
SYMBOL_GLOSSARY = {
    "P_t": "Close price at bar t (vendor adjusted close).",
    "P_{t-1}": "Close price at the previous bar.",
    "r_t": "Log return at bar t.",
    "R_t": "Simple percent return at bar t.",
    "y_t": "Modeling target after the chosen transform and differencing.",
    "d": "Integer differencing order applied to the return series.",
    r"\Delta^d": "d-fold first difference operator.",
    "L": "Sequence length (lookback window in bars).",
    r"\mathbf{x}_{t-L:t-1}": "Feature matrix for the L bars ending at t-1.",
    r"\hat y_t": "Model prediction of the target at bar t.",
    r"\hat r_t": "Predicted return used as a trading signal.",
    r"\mu": "Sample mean (training split only when used for scaling).",
    r"\sigma": "Sample standard deviation (training split only when used for scaling).",
    r"\tilde{\mathbf{x}}": "Feature vector after z-score scaling.",
    "T_t": "Trend component from seasonal decomposition.",
    "S_t": "Seasonal component from seasonal decomposition.",
    "e_t": "Residual component from seasonal decomposition.",
    "s": "Seasonal period in bars (user-chosen).",
    r"H_0": "Null hypothesis of the ADF test (unit root / non-stationary).",
    r"\pi_t": "Position at bar t (1 = long, 0 = flat).",
    "c": "Proportional transaction cost per unit position change.",
    "A": "Sharpe annualization factor (252 daily, 52 weekly, 12 monthly).",
    r"\bar r": "Mean of strategy (or buy-and-hold) period returns.",
    "s_r": "Standard deviation of those period returns.",
    r"E_t": "Equity index path from cumulative log returns.",
    r"f_\theta": "Fitted network with parameters θ.",
    "T": "Index of the last observed bar in the sample.",
    "w": "Rolling-window length in bars for engineered features.",
    r"m_t^{(w)}": "w-bar log-price momentum.",
    r"\mu_t^{(w)}": "Trailing rolling mean of the target over w bars.",
    r"\sigma_t^{(w)}": "Trailing rolling standard deviation over w bars.",
}


def render_symbol_legend(keys):
    """Third-person symbol table for the equations on the current tab."""
    rows = []
    for key in keys:
        plain = (
            key.replace(r"\mathbf{x}_{t-L:t-1}", "x_{t-L:t-1}")
            .replace(r"\tilde{\mathbf{x}}", "x~")
            .replace(r"\hat y_t", "yhat_t")
            .replace(r"\hat r_t", "rhat_t")
            .replace(r"\Delta^d", "Δ^d")
            .replace(r"H_0", "H0")
            .replace(r"\pi_t", "π_t")
            .replace(r"\bar r", "r̄")
            .replace(r"E_t", "E_t")
            .replace(r"f_\theta", "f_θ")
            .replace(r"\mu", "μ")
            .replace(r"\sigma", "σ")
            .replace(r"m_t^{(w)}", "m_t^(w)")
            .replace(r"\mu_t^{(w)}", "μ_t^(w)")
            .replace(r"\sigma_t^{(w)}", "σ_t^(w)")
        )
        defn = SYMBOL_GLOSSARY.get(key, "")
        if defn:
            rows.append({"Symbol": plain, "Definition": defn})
    if rows:
        st.markdown("**Symbol definitions**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def need_run_message():
    st.info(
        "No completed run is stored yet. Parameters are set in the sidebar; "
        "the pipeline is started with **Run pipeline**. "
        "The Methodology tab remains available without a run."
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def resolve_dates(period_mode, period_choice, start_date, end_date):
    if period_mode == "Custom date range":
        return start_date, end_date
    end = date.today()
    if period_choice == "YTD":
        return date(end.year, 1, 1), end
    days = config.PERIOD_DAYS[period_choice]
    return end - timedelta(days=days), end


def config_payload(
    ticker, start_date, end_date, interval, target_transform, diff_order,
    extra_features, seq_len, model_choice, train_mode, run_arima,
):
    return {
        "ticker": ticker,
        "start_date": str(start_date),
        "end_date": str(end_date),
        "interval": interval,
        "target_transform": target_transform,
        "diff_order": int(diff_order),
        "extra_features": list(extra_features),
        "seq_len": int(seq_len),
        "model_choice": model_choice,
        "train_mode": train_mode,
        "run_arima": bool(run_arima),
    }


def config_hash(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


@st.cache_data(ttl=3600, show_spinner=False)
def cached_fetch(ticker, start_date, end_date, interval):
    return fetch_ticker_data(ticker, str(start_date), str(end_date), interval)


@st.cache_data(show_spinner=False)
def cached_features(raw_df, target_transform, extra_features, diff_order):
    extra = tuple(extra_features)
    feature_df, feature_cols = build_feature_frame(
        raw_df, target_transform, list(extra), diff_order,
    )
    return feature_df, feature_cols


def build_model(model_choice, n_features):
    import torch
    from src.model import LSTMForecaster, TransformerForecaster

    torch.manual_seed(config.RANDOM_SEED)
    if model_choice == "LSTM":
        return LSTMForecaster(n_features)
    return TransformerForecaster(n_features)


def restore_model(model_choice, n_features, state_dict_cpu):
    import torch

    model = build_model(model_choice, n_features)
    model.load_state_dict({k: torch.tensor(v) for k, v in state_dict_cpu.items()})
    model.eval()
    return model


def state_dict_to_numpy(model):
    return {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}


def integrate_difference(z, prior_returns, d):
    """Recover single-period returns from a differenced target series.

    The pipeline's target is ``y = Δ^d r`` (d-fold first difference of the
    per-bar return). The models therefore score/predict ``y``, not the returns
    themselves; inverting it is what turns those into economically meaningful
    "returns" for the backtest and the implied-price forecast.

    Binomial inversion of Δ^d r_t = Σ_{j=0..d} (-1)^j C(d,j) r_{t-j} gives
        r_t = y_t + Σ_{j=1..d} (-1)^{j+1} C(d,j) r_{t-j}
    which needs the d returns immediately preceding the segment (passed as
    ``prior_returns``) so the reconstruction stays anchored to the real price
    path instead of carrying arbitrary integration constants.

    d=0 is the identity (y already is the return).
    """
    z = np.asarray(z, dtype=float)
    r = np.empty(len(z))
    tail = list(prior_returns[-d:]) if d else []
    for t in range(len(z)):
        val = float(z[t])
        for j in range(1, d + 1):
            val += float(comb(d, j)) * (-1.0) ** (j + 1) * tail[-j]
        r[t] = val
        tail.append(val)
    return r


def base_returns(raw_df, target_transform):
    """Per-bar underlying returns from prices, aligned to raw_df rows."""
    close = raw_df["Close"].reset_index(drop=True)
    if target_transform == "log_return":
        ret = np.log(close / close.shift(1)).values
    else:
        ret = (close / close.shift(1) - 1.0).values
    out = pd.DataFrame({
        "Date": raw_df["Date"].reset_index(drop=True),
        "return": ret,
    }).dropna().reset_index(drop=True)
    return out


def run_pipeline(cfg, progress_bar, status):
    """Execute fetch → features → train → baselines. Returns a serializable run dict."""
    import torch
    from src.evaluate import train_model, predict

    t0 = time.perf_counter()
    preset = config.TRAINING_PRESETS[cfg["train_mode"]]

    status.write("Stage 1/4 — market data")
    progress_bar.progress(0.05, text="Fetching OHLCV…")
    raw_df = cached_fetch(cfg["ticker"], cfg["start_date"], cfg["end_date"], cfg["interval"])

    status.write("Stage 2/4 — transforms and windows")
    progress_bar.progress(0.15, text="Building feature frame…")
    feature_df, feature_cols = cached_features(
        raw_df, cfg["target_transform"], tuple(cfg["extra_features"]), cfg["diff_order"],
    )

    if len(feature_df) < cfg["seq_len"] * 3:
        raise ValueError(
            f"Only {len(feature_df)} usable rows after transformation — insufficient for "
            f"sequence length {cfg['seq_len']} and a train/val/test split. "
            f"A wider range, coarser interval, or shorter sequence length is required."
        )

    window_data = ChronologicalWindowData(feature_df, feature_cols, cfg["seq_len"])
    splits = window_data.get_split_arrays()
    X_train, y_train, _ = splits["train"]
    X_val, y_val, _ = splits["val"]
    X_test, y_test, d_test = splits["test"]

    # recon_all[t] is the true single-period return backing feature row t
    # (d=0 ⇒ identity). Feature row t reconstructs raw return at index
    # (k0 + t), where k0 is the number of leading returns consumed by the
    # transforms (returns + rolling features each drop leading rows before
    # dropna). The d returns immediately before that index seed the inverse
    # difference, so reconstructed returns track the real price level rather
    # than an arbitrary integration constant.
    returns_df = base_returns(raw_df, cfg["target_transform"])
    ret_arr = returns_df["return"].values
    d = cfg["diff_order"]
    k0 = len(ret_arr) - len(feature_df)
    prior = list(ret_arr[max(0, k0 - d): k0])
    recon_all = []
    for yt in feature_df["target"].values:
        r_t = integrate_difference([yt], prior, d)[0]
        recon_all.append(r_t)
        prior = prior + [r_t]
        prior = prior[-d:]
    recon_all = np.asarray(recon_all, dtype=float)
    test_start = window_data.n_train + window_data.n_val

    if len(X_train) < 20 or len(X_val) < 5 or len(X_test) < 5:
        raise ValueError(
            f"Too few windows after the chronological split "
            f"(train={len(X_train)}, val={len(X_val)}, test={len(X_test)}). "
            f"A wider range or shorter sequence length is required."
        )

    status.write("Stage 3/4 — neural training")
    progress_bar.progress(0.25, text="Training…")

    def _progress(epoch, max_epochs, train_loss, val_loss):
        frac = 0.25 + 0.50 * min(epoch / max_epochs, 1.0)
        progress_bar.progress(
            frac,
            text=f"Epoch {epoch}/{max_epochs} — train {train_loss:.5f}, val {val_loss:.5f}",
        )

    np.random.seed(config.RANDOM_SEED)
    torch.manual_seed(config.RANDOM_SEED)

    n_features = X_train.shape[-1]
    model = build_model(cfg["model_choice"], n_features)
    model, history = train_model(
        model, X_train, y_train, X_val, y_val,
        progress_callback=_progress,
        max_epochs=preset["max_epochs"],
        patience=preset["patience"],
    )

    test_pred = predict(model, X_test)
    naive_pred = np.zeros_like(y_test)

    pred_map = {
        cfg["model_choice"]: test_pred,
        "Naive": naive_pred,
    }
    results = {
        cfg["model_choice"]: regression_metrics(y_test, test_pred),
        "Naive": regression_metrics(y_test, naive_pred),
    }

    # --- Invert targets into single-period returns for Forecast/Backtest tabs ---
    # True returns backing the test segment, and the d returns just before it
    # used to anchor the inverse-difference of predicted targets.
    recon_test_true = recon_all[test_start: test_start + len(y_test)]
    prior_true = recon_all[max(0, test_start - d): test_start]

    def _to_returns(z_series, prior):
        return integrate_difference(np.asarray(z_series, dtype=float), prior, d)

    ret_test_true = recon_test_true
    ret_pred_map = {k: _to_returns(v, prior_true) for k, v in pred_map.items()}

    arima_note = None
    if cfg["run_arima"]:
        status.write("Stage 4/4 — walk-forward ARIMA")
        progress_bar.progress(0.80, text="Fitting walk-forward ARIMA…")
        train_val_returns = np.concatenate([y_train, y_val])
        try:
            arima_pred = arima_walk_forward(train_val_returns, y_test)
            pred_map["ARIMA"] = arima_pred
            results["ARIMA"] = regression_metrics(y_test, arima_pred)
        except Exception as exc:
            arima_note = str(exc)
    else:
        status.write("Stage 4/4 — ARIMA omitted")
        progress_bar.progress(0.90, text="ARIMA disabled for this run")

    latest_window = window_data.latest_window()
    with torch.no_grad():
        next_pred = float(model(torch.from_numpy(latest_window).unsqueeze(0)).item())
    # Invert the one-step differenced target into a single-period return.
    next_return = integrate_difference([next_pred], recon_all[-d:], d)[0]

    progress_bar.progress(1.0, text="Complete")
    elapsed = time.perf_counter() - t0

    # Stationarity tests on target (cheap; stored for stationarity tab)
    adf_result = adf_test(feature_df["target"])
    kpss_result = kpss_test(feature_df["target"])
    verdict = stationarity_verdict(adf_result, kpss_result)

    return {
        "cfg": cfg,
        "cfg_hash": config_hash(cfg),
        "elapsed_sec": elapsed,
        "raw_df": raw_df,
        "feature_df": feature_df,
        "feature_cols": feature_cols,
        "adf_result": adf_result,
        "kpss_result": kpss_result,
        "stationarity_verdict": verdict,
        "split_sizes": {
            "train": len(X_train),
            "val": len(X_val),
            "test": len(X_test),
            "n_features": n_features,
            "n_bars_raw": len(raw_df),
            "n_bars_feat": len(feature_df),
        },
        "history": history,
        "metrics": results,
        "pred_map": {k: np.asarray(v) for k, v in pred_map.items()},
        "y_test": np.asarray(y_test),
        "d_test": d_test,
        "model_choice": cfg["model_choice"],
        "n_features": n_features,
        "state_dict": state_dict_to_numpy(model),
        "latest_window": latest_window,
        "next_pred": next_pred,
        "next_return": next_return,
        "ret_test_true": np.asarray(ret_test_true),
        "ret_pred_map": {k: np.asarray(v) for k, v in ret_pred_map.items()},
        "arima_note": arima_note,
        "seq_len": cfg["seq_len"],
    }


# ---------------------------------------------------------------------------
# Tab renderers
# ---------------------------------------------------------------------------

def tab_price(run):
    st.subheader("Price series")
    st.markdown(
        "OHLCV bars are loaded from Yahoo Finance for the selected range. "
        "Close prices follow the vendor adjusted-close convention (`auto_adjust=True`)."
    )
    st.latex(r"P_t=\text{adjusted close at bar }t")
    render_symbol_legend(["P_t"])

    if run is None:
        need_run_message()
        return

    raw_df = run["raw_df"]
    ticker = run["cfg"]["ticker"]

    fig = go.Figure(data=[go.Candlestick(
        x=raw_df["Date"], open=raw_df["Open"], high=raw_df["High"],
        low=raw_df["Low"], close=raw_df["Close"], name=ticker,
    )])
    fig.update_layout(title=f"{ticker} OHLC", xaxis_rangeslider_visible=False, **PLOTLY_LAYOUT)
    st.plotly_chart(fig, use_container_width=True)

    fig_vol = go.Figure(data=[go.Bar(x=raw_df["Date"], y=raw_df["Volume"], name="Volume")])
    fig_vol.update_layout(title="Volume", **PLOTLY_LAYOUT)
    st.plotly_chart(fig_vol, use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Bars", f"{len(raw_df):,}")
    c2.metric("Start", str(pd.Timestamp(raw_df["Date"].iloc[0]).date()))
    c3.metric("End", str(pd.Timestamp(raw_df["Date"].iloc[-1]).date()))


def _stationarity_live_verdict(run):
    """Third-person paragraph tying ADF+KPSS results to the current target."""
    cfg = run["cfg"]
    adf = run.get("adf_result") or {}
    kpss = run.get("kpss_result") or {}
    verdict = run.get("stationarity_verdict") or {}
    ticker = cfg["ticker"]
    transform = cfg["target_transform"]
    d = cfg["diff_order"]

    parts = [
        f"For **{ticker}**, the modeling target uses `{transform}` with differencing "
        f"order $d={d}$."
    ]

    if adf.get("p_value") is not None:
        rej = "rejected" if adf.get("is_stationary") else "not rejected"
        parts.append(
            f"ADF $p={adf['p_value']:.4f}$: the unit-root null $H_0$ is **{rej}** "
            f"at 5%."
        )
    if kpss.get("p_value") is not None:
        rej = "rejected" if not kpss.get("is_stationary") else "not rejected"
        parts.append(
            f"KPSS $p={kpss['p_value']:.4f}$: the stationarity null $H_0$ is "
            f"**{rej}** at 5%."
        )

    label = verdict.get("label")
    if label == "stationary":
        parts.append(
            "**Joint reading:** both tests support treating $y_t$ as stationary "
            "at the 5% level for this sample."
        )
    elif label == "non_stationary":
        parts.append(
            "**Joint reading:** both tests point away from stationarity. "
            "A higher $d$, a different transform, or an explicit limitation should "
            "be considered before interpreting RMSE as if $y_t$ were well-behaved."
        )
    elif label == "mixed":
        parts.append(
            "**Joint reading:** ADF and KPSS **disagree**. That is common on finite "
            "samples. Conservative reading: stationarity is not settled; "
            "inspect $d$, plot $y_t$, and do not over-claim."
        )
    elif label == "adf_only_stationary":
        parts.append(
            "**Joint reading:** ADF supports stationarity; KPSS was unavailable. "
            "The claim rests on ADF alone."
        )
    elif label == "kpss_only_stationary":
        parts.append(
            "**Joint reading:** KPSS is consistent with stationarity; ADF was "
            "unavailable. The claim rests on KPSS alone."
        )

    parts.append(
        "Failing to reject a null is not proof of that null; test power and sample "
        "length matter."
    )
    return " ".join(parts)


def tab_stationarity(run):
    st.subheader("Target series and stationarity")

    # ----- Concept: what stationarity means -----
    st.markdown("#### What stationarity means")
    st.markdown(
        "A series $y_t$ is **weakly (covariance) stationary** when its first and "
        "second moments do not depend on calendar time:"
    )
    st.latex(r"\mathbb{E}[y_t]=\mu,\quad \mathrm{Var}(y_t)=\sigma^2,\quad "
             r"\mathrm{Cov}(y_t,y_{t-k})=\gamma_k")
    st.markdown(
        r"- $\mu,\sigma^2$ are constant (no drifting mean or exploding variance)."
        "\n- Autocovariance $\gamma_k$ depends on the **lag** $k$ only, not on $t$."
        "\n- A shock dies out over time; it does not permanently shift the level."
    )
    st.markdown(
        "**Why it matters for this pipeline.** Many forecasting models and error "
        "metrics behave more cleanly when the **target** $y_t$ is roughly stationary. "
        "Raw prices $P_t$ often behave like integrated processes (e.g. random walk "
        "components). The usual working series is a return, optionally differenced:"
    )
    st.latex(r"r_t = \log\frac{P_t}{P_{t-1}},\quad "
             r"R_t = \frac{P_t - P_{t-1}}{P_{t-1}},\quad "
             r"y_t = \Delta^{d} r_t \ \text{or}\ \Delta^{d} R_t")
    st.markdown(
        "Working rule: *prices are often treated as non-stationary; returns "
        r"(and further $\Delta^d$ if needed) are the series that is tested and modeled.*"
    )
    render_symbol_legend(["P_t", "P_{t-1}", "r_t", "R_t", "y_t", "d", r"\Delta^d"])

    # ----- ADF -----
    st.markdown("#### Augmented Dickey–Fuller (ADF)")
    st.markdown(
        "ADF is a **unit-root test**. A unit root means shocks have a permanent "
        "effect (classic non-stationary case)."
    )
    st.latex(r"H_0^{\mathrm{ADF}}:\ \text{unit root (non-stationary)}")
    st.latex(r"H_1^{\mathrm{ADF}}:\ \text{no unit root (stationary alternative)}")
    st.markdown(
        """
| Result | Meaning | What to say |
|--------|---------|-------------|
| $p < 0.05$ | Reject $H_0^{ADF}$ | Evidence that $y_t$ is stationary at 5%. |
| $p \\ge 0.05$ | Do not reject $H_0^{ADF}$ | Cannot claim stationarity from ADF alone. |
"""
    )
    st.caption(
        "Low p-value → reject unit root → evidence of stationarity. "
        "That is the opposite reading from KPSS below."
    )

    # ----- KPSS -----
    st.markdown("#### KPSS test")
    st.markdown(
        "KPSS uses the **opposite null**. It is run together with ADF so that "
        "agreement and disagreement are both visible."
    )
    st.latex(r"H_0^{\mathrm{KPSS}}:\ \text{series is level-stationary}")
    st.latex(r"H_1^{\mathrm{KPSS}}:\ \text{unit root (non-stationary)}")
    st.markdown(
        """
| Result | Meaning | What to say |
|--------|---------|-------------|
| $p \\ge 0.05$ | Do not reject $H_0^{KPSS}$ | Consistent with stationarity. |
| $p < 0.05$ | Reject $H_0^{KPSS}$ | Evidence against stationarity. |
"""
    )
    st.markdown("**Joint reading (ADF + KPSS)**")
    st.markdown(
        """
| ADF | KPSS | Reading |
|-----|------|---------|
| Reject unit root | Keep stationarity null | **Stationary** (both agree) |
| Keep unit root | Reject stationarity | **Non-stationary** (both agree) |
| Disagree | Disagree | **Mixed** — do not over-claim; check $d$ and the plot |
"""
    )

    with st.expander("Stationarity checklist (≈60 s)", expanded=True):
        st.markdown(
            r"""
1. **Stationarity** — mean, variance, and lag-autocovariance of $y_t$ do not depend on time; shocks die out.
2. **Prices vs returns** — $P_t$ is often integrated; the pipeline models $r_t$ or $R_t$, then optional $\Delta^d$.
3. **ADF** — $H_0$ = unit root. Small $p$ → reject → evidence of **stationarity**.
4. **KPSS** — $H_0$ = stationary. Small $p$ → reject → evidence of **non-stationarity**.
5. **Both** — agreement strengthens the claim; disagreement means the sample is inconclusive.
6. **If non-stationary on screen** — raise $d$, change transform, or state the limit; the chronological split is separate from this claim.
7. **Caveat** — failing to reject a null is not proof of that null.
"""
        )

    if run is None:
        need_run_message()
        return

    # Recompute KPSS if older session_state lacks it
    feature_df = run["feature_df"]
    cfg = run["cfg"]
    interval = cfg["interval"]
    adf_result = run.get("adf_result") or adf_test(feature_df["target"])
    kpss_result = run.get("kpss_result") or kpss_test(feature_df["target"])
    verdict = run.get("stationarity_verdict") or stationarity_verdict(adf_result, kpss_result)
    run["adf_result"] = adf_result
    run["kpss_result"] = kpss_result
    run["stationarity_verdict"] = verdict

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=feature_df["Date"], y=feature_df["target"],
        mode="lines", line=dict(width=1), name="target y_t",
    ))
    fig.update_layout(
        title=f"Target y_t ({cfg['target_transform']}, d={cfg['diff_order']})",
        **PLOTLY_LAYOUT,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Live test results")
    st.markdown(_stationarity_live_verdict(run))

    c_adf, c_kpss = st.columns(2)
    with c_adf:
        st.markdown("**ADF**")
        if adf_result.get("p_value") is not None:
            m1, m2, m3 = st.columns(3)
            m1.metric("Statistic", f"{adf_result['statistic']:.3f}")
            m2.metric("p-value", f"{adf_result['p_value']:.4f}")
            m3.metric("Stationary @5%?", "Yes" if adf_result["is_stationary"] else "No")
            with st.expander("ADF critical values"):
                st.json(adf_result["critical_values"])
        else:
            st.info(adf_result.get("note", "ADF unavailable."))

    with c_kpss:
        st.markdown("**KPSS** (level stationarity)")
        if kpss_result.get("p_value") is not None:
            m1, m2, m3 = st.columns(3)
            m1.metric("Statistic", f"{kpss_result['statistic']:.3f}")
            m2.metric("p-value", f"{kpss_result['p_value']:.4f}")
            m3.metric("Stationary @5%?", "Yes" if kpss_result["is_stationary"] else "No")
            with st.expander("KPSS critical values"):
                st.json(kpss_result["critical_values"])
            st.caption(
                "statsmodels may clip KPSS p-values to a bounded range "
                "(often near 0.01–0.10); use the joint table above, not p alone."
            )
        else:
            st.info(kpss_result.get("note", "KPSS unavailable."))

    label = verdict.get("label")
    if label == "stationary":
        st.success("Joint label: stationary (ADF and KPSS agree at 5%).")
    elif label == "non_stationary":
        st.warning(
            "Joint label: non-stationary (both tests). "
            "Consider increasing differencing order d in the sidebar and re-running."
        )
    elif label == "mixed":
        st.warning(
            "Joint label: mixed (ADF and KPSS disagree). "
            "State the disagreement; do not claim a settled stationarity result."
        )

    st.markdown("#### Seasonal decomposition")
    st.markdown(
        "Additive decomposition splits \(y_t\) into slow level (\(T_t\)), repeating "
        "seasonal pattern (\(S_t\)), and leftover (\(e_t\)). Period \(s\) is chosen "
        "from domain knowledge (e.g. 5 for a trading week on daily bars)."
    )
    st.latex(r"y_t = T_t + S_t + e_t \quad \text{(additive)}")
    render_symbol_legend(["y_t", "T_t", "S_t", "e_t", "s"])
    default_period = {"1d": 5, "1wk": 4, "1mo": 12}.get(interval, 12)
    decomp_period = st.number_input(
        "Period s (bars)", min_value=2, value=int(default_period), key="decomp_period",
    )
    decomp_result = decompose(
        feature_df.set_index("Date")["target"], period=int(decomp_period),
    )
    if decomp_result is not None:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=decomp_result["trend"].index, y=decomp_result["trend"], name="Trend T_t",
        ))
        fig2.add_trace(go.Scatter(
            x=decomp_result["seasonal"].index, y=decomp_result["seasonal"], name="Seasonal S_t",
        ))
        fig2.add_trace(go.Scatter(
            x=decomp_result["resid"].index, y=decomp_result["resid"], name="Residual e_t",
        ))
        fig2.update_layout(
            title=f"Additive decomposition (s = {int(decomp_period)})",
            **PLOTLY_LAYOUT,
        )
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info(
            "Insufficient length for the chosen decomposition period. "
            "A shorter period or a wider sample is required."
        )


def tab_training(run):
    st.subheader("Training and test comparison")
    st.markdown(
        "Sliding windows are formed under a chronological split. Feature scaling uses "
        "training-split moments only. The selected network is fit by MSE with early "
        "stopping. Test metrics are compared to a zero forecast and, when enabled, "
        "walk-forward ARIMA."
    )
    st.latex(r"\mathbf{x}_{t-L:t-1}\mapsto y_t")
    st.latex(r"\mathrm{MSE}=\frac{1}{n}\sum_{i=1}^{n}(\hat y_i-y_i)^2,\quad "
             r"\mathrm{RMSE}=\sqrt{\mathrm{MSE}},\quad "
             r"\mathrm{MAE}=\frac{1}{n}\sum_{i=1}^{n}|\hat y_i-y_i|")
    st.latex(r"\mathrm{DirAcc}=\frac{1}{n}\sum_{i=1}^{n}"
             r"\mathbf{1}\{\mathrm{sign}(\hat y_i)=\mathrm{sign}(y_i)\}")
    st.latex(r"\text{Naive: }\hat y_t = 0")
    render_symbol_legend([
        r"\mathbf{x}_{t-L:t-1}", "L", "y_t", r"\hat y_t",
        r"\mu", r"\sigma", r"\tilde{\mathbf{x}}",
    ])
    st.markdown(
        "- **MSE / RMSE / MAE** — squared, root-squared, and absolute error on the test targets.\n"
        "- **DirAcc** — fraction of bars where the sign of the prediction matches the sign of the realized target.\n"
        "- **Naive** — constant zero prediction (no change in the return target)."
    )

    if run is None:
        need_run_message()
        return

    ss = run["split_sizes"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Train windows", ss["train"])
    c2.metric("Val windows", ss["val"])
    c3.metric("Test windows", ss["test"])
    c4.metric("Features", ss["n_features"])

    st.markdown("#### Test-set metrics")
    metrics_df = pd.DataFrame(run["metrics"]).T
    st.dataframe(
        metrics_df.style.format({
            "RMSE": "{:.5f}", "MAE": "{:.5f}", "DirectionalAccuracy": "{:.1%}",
        }),
        use_container_width=True,
    )
    if run.get("arima_note"):
        st.warning(f"ARIMA baseline was not fit: {run['arima_note']}")

    history = run["history"]
    fig_loss = go.Figure()
    fig_loss.add_trace(go.Scatter(y=[h["train_loss"] for h in history], name="Train loss"))
    fig_loss.add_trace(go.Scatter(y=[h["val_loss"] for h in history], name="Val loss"))
    fig_loss.update_layout(title="Training curve (MSE)", xaxis_title="Epoch", **PLOTLY_LAYOUT)
    st.plotly_chart(fig_loss, use_container_width=True)

    st.markdown("#### Predicted vs actual (test)")
    pred_map = run["pred_map"]
    choice = st.selectbox("Series", list(pred_map.keys()), key="pred_choice")
    fig_pred = go.Figure()
    fig_pred.add_trace(go.Scatter(
        x=run["d_test"], y=run["y_test"], name="Actual", line=dict(width=1),
    ))
    fig_pred.add_trace(go.Scatter(
        x=run["d_test"], y=pred_map[choice], name=f"{choice} predicted", line=dict(width=1),
    ))
    fig_pred.update_layout(**PLOTLY_LAYOUT)
    st.plotly_chart(fig_pred, use_container_width=True)


def tab_backtest(run):
    st.subheader("Long / flat backtest (test segment)")
    st.markdown(
        "A long/flat rule is applied on the test segment. Transaction costs are charged "
        "on position changes. The Sharpe ratio uses an annualization factor matched to "
        "bar frequency. The construction is a single-signal demonstration, not a "
        "deployable strategy."
    )
    st.latex(r"\pi_t = \mathbf{1}\{\hat r_t > 0\}")
    st.latex(r"r^\pi_t = \pi_t\, r_t - c\,|\pi_t - \pi_{t-1}|")
    st.latex(r"\widehat{\mathrm{SR}} = \frac{\bar r}{s_r}\sqrt{A},\quad "
             r"A\in\{252,52,12\}")
    st.latex(r"E_t = \exp\!\Big(\sum_{u\le t} r^\pi_u\Big)\quad\text{(log-return path)}")
    render_symbol_legend([
        r"\pi_t", r"\hat r_t", "r_t", "c", r"\bar r", "s_r", "A", r"E_t",
    ])

    if run is None:
        need_run_message()
        return

    interval = run["cfg"]["interval"]
    ann = ANNUALIZATION_FACTOR.get(interval, 252)
    st.caption(f"Annualization factor for interval `{interval}`: A = {ann}. "
               f"Cost = {config.TRANSACTION_COST_BPS} bps per turn.")

    choice = st.selectbox("Signal source", list(run["pred_map"].keys()), key="bt_choice")
    ret_true = run.get("ret_test_true", run["y_test"])
    ret_pred = run.get("ret_pred_map", run["pred_map"])[choice]
    bt = backtest(ret_true, ret_pred, annualization_factor=ann)

    col1, col2, col3 = st.columns(3)
    col1.metric("Strategy total return", f"{bt['strategy']['total_return']:.1%}")
    col2.metric("Strategy ann. Sharpe", f"{bt['strategy']['annualized_sharpe']:.2f}")
    col3.metric("Strategy max drawdown", f"{bt['strategy']['max_drawdown']:.1%}")

    col4, col5, col6 = st.columns(3)
    col4.metric("Buy & hold total return", f"{bt['buy_and_hold']['total_return']:.1%}")
    col5.metric("Buy & hold ann. Sharpe", f"{bt['buy_and_hold']['annualized_sharpe']:.2f}")
    col6.metric("Buy & hold max drawdown", f"{bt['buy_and_hold']['max_drawdown']:.1%}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=run["d_test"], y=bt["strategy"]["equity_curve"], name=f"{choice} strategy",
    ))
    fig.add_trace(go.Scatter(
        x=run["d_test"], y=bt["buy_and_hold"]["equity_curve"], name="Buy & hold",
    ))
    fig.update_layout(title="Equity curve (test period)", **PLOTLY_LAYOUT)
    st.plotly_chart(fig, use_container_width=True)


def tab_forecast(run):
    st.subheader("Next-period forecast")
    st.markdown(
        "The most recent length-L window is passed through the fitted network. "
        "An implied next price is obtained by inverting the return transform. "
        "The output is not investment advice."
    )
    st.latex(r"\hat r_{T+1} = f_\theta(\mathbf{x}_{T-L+1:T})")
    st.latex(r"P_{T+1} = P_T e^{\hat r}\ \text{(log return)},\quad "
             r"P_{T+1} = P_T(1+\hat r)\ \text{(pct return)}")
    st.markdown(
        "_When differencing $d>0$, the network predicts $\\Delta^d r_{T+1}$; the "
        "inverse difference is applied first so the implied price uses the true "
        "single-period return $\\hat r_{T+1}$._"
    )
    render_symbol_legend(["T", "L", r"f_\theta", r"\hat r_t", "P_t"])

    if run is None:
        need_run_message()
        return

    raw_df = run["raw_df"]
    cfg = run["cfg"]
    next_return = run.get("next_return", run.get("next_pred"))
    last_close = float(raw_df["Close"].iloc[-1])
    last_date = pd.Timestamp(raw_df["Date"].iloc[-1])

    if cfg["target_transform"] == "log_return":
        implied_price = last_close * float(np.exp(next_return))
    else:
        implied_price = last_close * (1.0 + next_return)

    col1, col2, col3 = st.columns(3)
    col1.metric("Latest date", str(last_date.date()))
    col1.metric("Latest close", f"{last_close:,.2f}")
    col2.metric(
        f"{run['model_choice']} forecast ({cfg['target_transform']})",
        f"{next_return:+.4f}",
    )
    col3.metric("Implied next price", f"{implied_price:,.2f}")

    st.warning(
        "The figure is a model output conditioned on the configured sample and "
        "transforms. Test-set metrics on the Training tab characterize holdout error "
        "for the same fit; they do not validate live trading use."
    )


def tab_methodology():
    st.subheader("Methodology")
    st.markdown(
        "Definitions used by the pipeline. Stages are stated once with governing "
        "equations, symbol definitions, and leakage rules."
    )

    st.markdown("### Notation index")
    gloss_rows = [
        {"Symbol": k.replace(r"\mathbf{x}_{t-L:t-1}", "x_{t-L:t-1}")
                    .replace(r"\tilde{\mathbf{x}}", "x̃")
                    .replace(r"\hat y_t", "ŷ_t")
                    .replace(r"\hat r_t", "r̂_t")
                    .replace(r"\Delta^d", "Δᵈ")
                    .replace(r"H_0", "H₀")
                    .replace(r"\pi_t", "π_t")
                    .replace(r"\bar r", "r̄")
                    .replace(r"f_\theta", "f_θ")
                    .replace(r"\mu", "μ")
                    .replace(r"\sigma", "σ")
                    .replace(r"m_t^{(w)}", "m_t⁽ʷ⁾")
                    .replace(r"\mu_t^{(w)}", "μ_t⁽ʷ⁾")
                    .replace(r"\sigma_t^{(w)}", "σ_t⁽ʷ⁾")
                    .replace(r"E_t", "E_t"),
         "Definition": v}
        for k, v in SYMBOL_GLOSSARY.items()
    ]
    st.dataframe(pd.DataFrame(gloss_rows), hide_index=True, use_container_width=True)

    st.markdown("### 1. Data")
    st.markdown(
        "OHLCV is requested from Yahoo Finance via `yfinance` for a single ticker, "
        "date range, and bar interval. Identical requests are cached in-session for "
        "one hour. No offline dataset is bundled. If a download fails, a second path "
        "(`Ticker.history`) and a period-based pull are attempted before an error is raised."
    )

    st.markdown("### 2. Transforms and features")
    st.latex(r"r_t=\log\frac{P_t}{P_{t-1}}\quad\text{or}\quad "
             r"R_t=\frac{P_t-P_{t-1}}{P_{t-1}}")
    st.latex(r"y_t=\Delta^d r_t\ \text{or}\ \Delta^d R_t,\quad d\in\{0,1,2\}")
    st.latex(r"\mu_t^{(w)}=\frac{1}{w}\sum_{i=0}^{w-1} y_{t-i},\quad "
             r"\sigma_t^{(w)}=\sqrt{\frac{1}{w-1}\sum_{i=0}^{w-1}"
             r"(y_{t-i}-\mu_t^{(w)})^2}")
    st.latex(r"m_t^{(w)}=\log P_t-\log P_{t-w}")
    render_symbol_legend([
        "P_t", "r_t", "R_t", "y_t", "d", "w",
        r"\mu_t^{(w)}", r"\sigma_t^{(w)}", r"m_t^{(w)}",
    ])
    st.markdown(
        "Rolling statistics use trailing windows only. Centered windows are not used. "
        "Stationarity of $y_t$ is **checked** (ADF + KPSS) on the Stationarity tab; "
        "it is not assumed from the transform alone."
    )

    st.markdown("### 3. Split, scaling, windows")
    st.markdown(
        "Observations are ordered by time. Fractions are train 70%, validation 15%, "
        "test 15%. The feature scaler is fit on the training block only:"
    )
    st.latex(r"\tilde{\mathbf{x}}=\frac{\mathbf{x}-\hat\mu_{\mathrm{train}}}"
             r"{\hat\sigma_{\mathrm{train}}}")
    st.markdown(
        "A window may read history that crosses a split boundary. The supervised "
        "label for that window always lies at or after the split that owns the window."
    )
    st.latex(r"(\mathbf{x}_{t-L:t-1},\, y_t),\quad t\ \text{in split}")
    render_symbol_legend([r"\tilde{\mathbf{x}}", r"\mu", r"\sigma", "L", "y_t"])

    st.markdown("### 4. Models")
    st.markdown(
        "**LSTM.** A stacked LSTM maps the scaled window to the last hidden state; "
        "a small MLP head emits a scalar."
    )
    st.latex(r"\hat y_t = g\!\left(\mathrm{LSTM}(\tilde{\mathbf{x}}_{t-L:t-1})\right)")
    st.markdown(
        "**Transformer.** Inputs are projected to model dimension, positional "
        "encoding is added, and a causal encoder mask prevents attention to future "
        "steps within the window. The final position feeds the same style of head."
    )
    st.latex(r"\mathrm{mask}_{ij}=-\infty\ \text{for}\ j>i")
    render_symbol_legend([r"\hat y_t", r"\tilde{\mathbf{x}}", "L"])

    st.markdown("### 5. Training objective")
    st.latex(r"\mathcal{L}=\mathrm{MSE}(\hat y, y)")
    st.markdown(
        "Adam with weight decay and gradient clipping is used. Early stopping "
        "monitors validation MSE. Training budgets: Fast (12 epochs, patience 4), "
        "Standard (25, 6), Full (40, 8)."
    )

    st.markdown("### 6. Baselines and metrics")
    st.latex(r"\text{Naive: }\hat y_t=0")
    st.markdown(
        "ARIMA (optional): parameters are fit on the train+validation target path; "
        "one-step forecasts on the test path update state without refitting "
        "(`append`, `refit=False`). Default order (2,0,1) with fallback (1,0,0)."
    )
    st.latex(r"\mathrm{RMSE},\ \mathrm{MAE},\ "
             r"\mathrm{DirAcc}=\tfrac{1}{n}\sum\mathbf{1}"
             r"\{\mathrm{sign}(\hat y)=\mathrm{sign}(y)\}")

    st.markdown("### 7. Backtest")
    st.latex(r"\pi_t=\mathbf{1}\{\hat r_t>0\},\quad "
             r"r^\pi_t=\pi_t r_t-c|\Delta\pi_t|")
    st.latex(r"\widehat{\mathrm{SR}}=\frac{\bar r}{s_r}\sqrt{A},\quad "
             r"A=252\ (1\mathrm{d}),\ 52\ (1\mathrm{wk}),\ 12\ (1\mathrm{mo})")
    render_symbol_legend([r"\pi_t", r"\hat r_t", "c", "A", r"\bar r", "s_r"])
    st.markdown(
        f"Default cost c corresponds to {config.TRANSACTION_COST_BPS} basis points "
        "per unit position change. Equity is formed from cumulative log returns."
    )

    st.markdown("### 8. Limits")
    st.markdown(
        "- Network access to Yahoo Finance is required at fetch time.\n"
        "- Training runs on CPU inside the app session; epoch budgets are capped.\n"
        "- ARIMA order is fixed, not selected by AIC search.\n"
        "- Short listings or sparse bars may yield too few windows for a split.\n"
        "- The backtest omits risk limits, borrow, overnight gaps beyond bar returns, "
        "and execution microstructure."
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    st.title("Market Time-Series Forecasting")
    st.caption(
        "Live OHLCV is retrieved via yfinance. Returns, differencing, and engineered "
        "features are selected before an LSTM or Transformer is trained under a "
        "chronological split and scored against naive and optional walk-forward ARIMA "
        "baselines."
    )

    with st.sidebar:
        st.header("1. Data")
        ticker = st.text_input("Ticker", value="AAPL").strip().upper()

        period_mode = st.radio(
            "Range mode", ["Quick period", "Custom date range"], horizontal=True,
        )
        if period_mode == "Quick period":
            period_choice = st.selectbox(
                "Period", config.PERIOD_OPTIONS,
                index=config.PERIOD_OPTIONS.index("5y"),
            )
            start_date, end_date = resolve_dates(period_mode, period_choice, None, None)
            st.caption(f"{start_date} → {end_date}")
        else:
            period_choice = None
            start_date = st.date_input(
                "Start", value=date.today() - timedelta(days=365 * 5),
            )
            end_date = st.date_input("End", value=date.today())

        interval = st.selectbox(
            "Interval", ["1d", "1wk", "1mo"], index=0,
            help="Bar frequency. Intraday intervals are omitted (vendor lookback caps).",
        )

        st.header("2. Transforms")
        target_transform = st.radio(
            "Target", ["log_return", "pct_return"], index=0,
            help=r"log_return: r_t = log(P_t/P_{t-1}); pct_return: R_t = (P_t-P_{t-1})/P_{t-1}",
        )
        diff_order = st.slider(
            "Differencing order d", 0, 2, 0,
            help="Additional Δ^d applied to the return series before modeling.",
        )
        extra_features = st.multiselect(
            "Features", config.EXTRA_FEATURE_OPTIONS,
            default=["rolling_mean_3", "rolling_vol_3", "momentum_12"],
        )

        st.header("3. Model")
        seq_len = st.slider("Sequence length L", 5, 60, 20)
        model_choice = st.selectbox("Network", ["LSTM", "Transformer"])
        train_mode = st.selectbox(
            "Training budget", list(config.TRAINING_PRESETS.keys()), index=1,
            help="Fast: 12 ep / pat 4 · Standard: 25 / 6 · Full: 40 / 8",
        )
        run_arima = st.checkbox(
            "Walk-forward ARIMA baseline", value=True,
            help="One-step ARIMA on the test path. Often the slowest stage.",
        )

        run_button = st.button(
            "Run pipeline", type="primary", use_container_width=True,
        )
        if st.button("Clear data cache", use_container_width=True):
            cached_fetch.clear()
            cached_features.clear()
            st.sidebar.success("Fetch and feature caches cleared.")

    cfg = config_payload(
        ticker, start_date, end_date, interval, target_transform, diff_order,
        extra_features, seq_len, model_choice, train_mode, run_arima,
    )
    current_hash = config_hash(cfg)

    if run_button:
        if not ticker:
            st.error("A ticker symbol is required.")
        elif start_date >= end_date:
            st.error("The start date must precede the end date.")
        else:
            # Avoid serving a stale empty/failed fetch from a prior session hour.
            cached_fetch.clear()
            progress_bar = st.progress(0.0, text="Starting…")
            status = st.empty()
            try:
                result = run_pipeline(cfg, progress_bar, status)
                st.session_state["run"] = result
                status.empty()
                st.success(
                    f"Run complete for {cfg['ticker']}: "
                    f"{result['split_sizes']['n_bars_raw']} bars, "
                    f"{result['elapsed_sec']:.1f}s."
                )
            except TickerDataError as exc:
                st.error(str(exc))
            except ValueError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Pipeline failure: {exc}")

    run = st.session_state.get("run")

    if run is not None:
        rc = run["cfg"]
        stale = run["cfg_hash"] != current_hash
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Ticker", rc["ticker"])
        m2.metric("Interval", rc["interval"])
        m3.metric("Bars", f"{run['split_sizes']['n_bars_raw']:,}")
        m4.metric("Model", rc["model_choice"])
        m5.metric("Budget", rc["train_mode"])
        m6.metric("Runtime", f"{run['elapsed_sec']:.1f}s")

        st.caption(
            f"Range {rc['start_date']} → {rc['end_date']} · "
            f"target={rc['target_transform']}, d={rc['diff_order']}, L={rc['seq_len']} · "
            f"ARIMA={'on' if rc['run_arima'] else 'off'} · "
            f"windows train/val/test = "
            f"{run['split_sizes']['train']}/{run['split_sizes']['val']}/{run['split_sizes']['test']}"
        )
        if stale:
            st.warning(
                "Sidebar settings differ from the run shown below. "
                "Displayed results refer to the prior configuration until the pipeline "
                "is run again."
            )
    else:
        st.info(
            "Parameters are set in the sidebar. **Run pipeline** executes fetch, "
            "transforms, training, and evaluation. All tabs stay visible; result "
            "panels fill after a successful run."
        )

    tab_p, tab_s, tab_t, tab_b, tab_f, tab_m = st.tabs([
        "Price",
        "Stationarity",
        "Training",
        "Backtest",
        "Forecast",
        "Methodology",
    ])

    with tab_p:
        tab_price(run)
    with tab_s:
        tab_stationarity(run)
    with tab_t:
        tab_training(run)
    with tab_b:
        tab_backtest(run)
    with tab_f:
        tab_forecast(run)
    with tab_m:
        tab_methodology()


if __name__ == "__main__":
    main()
