"""
Live market data loading via yfinance.

Requires outbound network access to Yahoo Finance at runtime. Downstream
modules are tested without network access (see tests/test_pipeline.py).
"""
from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf


class TickerDataError(Exception):
    """Raised when a ticker/date-range/interval combination returns no usable data."""


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize yfinance MultiIndex / single-level columns to flat OHLCV names."""
    if isinstance(df.columns, pd.MultiIndex):
        # Prefer field names (Close, Open, ...) over ticker symbols.
        level0 = [str(x) for x in df.columns.get_level_values(0)]
        ohlcv = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
        if any(name in ohlcv for name in level0):
            df = df.copy()
            df.columns = level0
        else:
            df = df.copy()
            df.columns = [str(x) for x in df.columns.get_level_values(-1)]

    # Deduplicate column names if MultiIndex collapse produced duplicates
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()].copy()

    rename = {}
    for c in df.columns:
        key = str(c).strip()
        low = key.lower().replace(" ", "")
        if low in ("adjclose", "adj_close"):
            rename[c] = "Close"
        elif key in ("Open", "High", "Low", "Close", "Volume"):
            rename[c] = key
    if rename:
        df = df.rename(columns=rename)
    return df


def _normalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    df = _flatten_columns(df)
    df = df.reset_index()

    date_col = None
    for cand in ("Date", "Datetime", "index", "Index"):
        if cand in df.columns:
            date_col = cand
            break
    if date_col is None:
        # First column often is the date after reset_index
        date_col = df.columns[0]

    df = df.rename(columns={date_col: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], utc=False, errors="coerce")
    if getattr(df["Date"].dt, "tz", None) is not None:
        df["Date"] = df["Date"].dt.tz_localize(None)

    if "Close" not in df.columns and "Adj Close" in df.columns:
        df["Close"] = df["Adj Close"]

    required = ["Date", "Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        return pd.DataFrame()

    out = df[required].copy()
    out = out.dropna(subset=["Date", "Close"]).sort_values("Date").reset_index(drop=True)
    return out


def _download_range(ticker: str, start_date: str, end_date: str, interval: str) -> pd.DataFrame:
    """Primary path: yf.download with settings that are stable on yfinance 1.x."""
    # yfinance treats `end` as exclusive; nudge forward one day so the UI end date is included.
    end_exclusive = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    attempts = [
        dict(
            tickers=ticker,
            start=start_date,
            end=end_exclusive,
            interval=interval,
            progress=False,
            auto_adjust=True,
            threads=False,
            multi_level_index=False,
            timeout=30,
        ),
        dict(
            tickers=ticker,
            start=start_date,
            end=end_exclusive,
            interval=interval,
            progress=False,
            auto_adjust=True,
            threads=False,
            timeout=30,
        ),
    ]
    for kwargs in attempts:
        try:
            raw = yf.download(**kwargs)
        except TypeError:
            # Older yfinance without multi_level_index / timeout
            kwargs.pop("multi_level_index", None)
            kwargs.pop("timeout", None)
            try:
                raw = yf.download(**kwargs)
            except Exception:
                continue
        except Exception:
            continue
        try:
            norm = _normalize_frame(raw)
        except Exception:
            # A normalization failure on one vendor frame should not abort the
            # whole fetch; fall through to the next attempt / fallback path.
            norm = pd.DataFrame()
        if not norm.empty:
            return norm
    return pd.DataFrame()


def _history_range(ticker: str, start_date: str, end_date: str, interval: str) -> pd.DataFrame:
    """Fallback: Ticker.history (different code path than download)."""
    end_exclusive = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    try:
        raw = yf.Ticker(ticker).history(
            start=start_date,
            end=end_exclusive,
            interval=interval,
            auto_adjust=True,
            actions=False,
        )
    except Exception:
        return pd.DataFrame()
    return _normalize_frame(raw)


def _history_period(ticker: str, start_date: str, end_date: str, interval: str) -> pd.DataFrame:
    """Fallback: period-based pull, then filter to the requested window."""
    try:
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
        span_days = max((end - start).days, 1)
        if span_days <= 35:
            period = "1mo"
        elif span_days <= 100:
            period = "3mo"
        elif span_days <= 200:
            period = "6mo"
        elif span_days <= 400:
            period = "1y"
        elif span_days <= 800:
            period = "2y"
        elif span_days <= 2000:
            period = "5y"
        elif span_days <= 4000:
            period = "10y"
        else:
            period = "max"

        raw = yf.Ticker(ticker).history(
            period=period,
            interval=interval,
            auto_adjust=True,
            actions=False,
        )
    except Exception:
        return pd.DataFrame()

    norm = _normalize_frame(raw)
    if norm.empty:
        return norm
    mask = (norm["Date"] >= pd.Timestamp(start_date)) & (norm["Date"] <= pd.Timestamp(end_date) + pd.Timedelta(days=1))
    return norm.loc[mask].reset_index(drop=True)


def fetch_ticker_data(ticker: str, start_date: str, end_date: str, interval: str = "1d") -> pd.DataFrame:
    """
    Fetch OHLCV for one ticker and return a flat DataFrame:
    Date, Open, High, Low, Close, Volume.
    """
    ticker = ticker.strip().upper()
    if not ticker:
        raise TickerDataError("A ticker symbol is required.")

    start_date = str(start_date)[:10]
    end_date = str(end_date)[:10]

    try:
        if pd.Timestamp(start_date) >= pd.Timestamp(end_date):
            raise TickerDataError("The start date must precede the end date.")
    except TickerDataError:
        raise
    except Exception:
        raise TickerDataError(f"Unrecognized dates: start={start_date}, end={end_date}.")

    # Cap end at "now" so a clock/skewed UI date does not confuse the vendor API.
    today = pd.Timestamp(datetime.utcnow().date())
    end_ts = min(pd.Timestamp(end_date), today + pd.Timedelta(days=1))
    end_date = end_ts.strftime("%Y-%m-%d")

    df = _download_range(ticker, start_date, end_date, interval)
    if df.empty:
        df = _history_range(ticker, start_date, end_date, interval)
    if df.empty:
        df = _history_period(ticker, start_date, end_date, interval)

    if df.empty:
        raise TickerDataError(
            f"No data returned for '{ticker}' between {start_date} and {end_date} "
            f"at interval '{interval}'. The symbol may be invalid, the range may be "
            f"empty for this interval, or Yahoo Finance may be temporarily unreachable. "
            f"Retry after clearing the app cache, or try another ticker (e.g. MSFT, ^GSPC)."
        )

    # Final clip to requested window
    df = df[
        (df["Date"] >= pd.Timestamp(start_date))
        & (df["Date"] <= pd.Timestamp(end_date) + pd.Timedelta(days=1))
    ].reset_index(drop=True)

    if len(df) < 30:
        raise TickerDataError(
            f"Only {len(df)} rows returned for '{ticker}' — too little data for a "
            f"meaningful time-series pipeline. A wider date range or a lower-frequency "
            f"interval is required."
        )
    return df
