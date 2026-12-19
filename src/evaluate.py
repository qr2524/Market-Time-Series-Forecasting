"""
Training loop and evaluation, factored to be callable either from the
Streamlit app (with a progress callback) or a plain script -- kept
independent of any UI framework so it is testable and reusable on its own.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader
from statsmodels.tsa.arima.model import ARIMA

from src import config
from src.dataset import WindowDataset


def train_model(model, X_train, y_train, X_val, y_val, progress_callback=None,
                max_epochs=None, patience=None):
    max_epochs = config.MAX_EPOCHS if max_epochs is None else int(max_epochs)
    patience = config.EARLY_STOP_PATIENCE if patience is None else int(patience)

    train_loader = DataLoader(WindowDataset(X_train, y_train), batch_size=config.BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    loss_fn = torch.nn.MSELoss()

    val_X_t = torch.from_numpy(X_val)
    val_y_t = torch.from_numpy(y_val)

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        epoch_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item() * len(xb)
        epoch_loss /= len(train_loader.dataset)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(val_X_t), val_y_t).item()
        history.append({"epoch": epoch, "train_loss": epoch_loss, "val_loss": val_loss})

        if progress_callback is not None:
            progress_callback(epoch, max_epochs, epoch_loss, val_loss)

        if val_loss < best_val_loss - 1e-7:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict(model, X: np.ndarray) -> np.ndarray:
    model.eval()
    return model(torch.from_numpy(X)).numpy()


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    directional_acc = float(np.mean(np.sign(y_true) == np.sign(y_pred)))
    return {"RMSE": rmse, "MAE": mae, "DirectionalAccuracy": directional_acc}


def arima_walk_forward(train_series: np.ndarray, eval_series: np.ndarray, order=(2, 0, 1)) -> np.ndarray:
    """Rolling one-step-ahead forecast (fit once, then append each realized
    value without re-estimating parameters as it is revealed; this is a
    forecasting exercise, not the econometric walk-forward that refits at
    every step).

    The preferred order is fit first; near-degenerate series that fail to
    fit it are retried against progressively simpler models until one fits,
    rather than crashing the app.
    """
    fallback_orders = [(1, 0, 0), (0, 0, 1), (1, 0, 1)]
    fitted = None
    trials = [order] + [o for o in fallback_orders if o != order]
    for candidate in trials:
        try:
            fitted = ARIMA(train_series, order=candidate).fit()
            break
        except Exception:
            continue
    if fitted is None:
        raise ValueError(
            "ARIMA could not be fit at any tested order on this (near-degenerate) "
            "return series."
        )
    preds = []
    for true_val in eval_series:
        forecast = fitted.forecast(steps=1)
        preds.append(float(np.asarray(forecast)[0]))
        fitted = fitted.append([true_val], refit=False)
    return np.array(preds)


def backtest(y_true_returns: np.ndarray, y_pred_returns: np.ndarray,
             annualization_factor: float, transaction_cost_bps: float = config.TRANSACTION_COST_BPS) -> dict:
    """
    `annualization_factor` must match the data's actual frequency: 252 for
    daily trading data, 52 for weekly, 12 for monthly. Hardcoding this to
    252 regardless of the user's chosen interval would silently misstate
    the Sharpe ratio for any non-daily selection -- exactly the kind of
    quiet bug that's easy to introduce once the pipeline supports more than
    one fixed dataset.
    """
    positions = (y_pred_returns > 0).astype(float)
    position_changes = np.abs(np.diff(np.concatenate([[0.0], positions])))
    costs = position_changes * (transaction_cost_bps / 10_000)
    strategy_returns = positions * y_true_returns - costs
    buy_hold_returns = y_true_returns

    def _stats(rets):
        cumulative = np.cumsum(rets)
        equity = np.exp(cumulative)
        running_max = np.maximum.accumulate(equity)
        drawdown = (equity - running_max) / running_max
        mean_r, std_r = float(np.mean(rets)), float(np.std(rets)) + 1e-8
        return {
            "total_return": float(equity[-1] - 1.0),
            "annualized_sharpe": float((mean_r / std_r) * np.sqrt(annualization_factor)),
            "max_drawdown": float(drawdown.min()),
            "equity_curve": equity.tolist(),
        }

    return {"strategy": _stats(strategy_returns), "buy_and_hold": _stats(buy_hold_returns)}
