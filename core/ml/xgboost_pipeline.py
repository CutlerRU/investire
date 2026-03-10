from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from core.ml.feature_schema import FEATURE_COLUMNS


@dataclass
class WalkForwardConfig:
    min_train_dates: int = 252
    test_dates: int = 21
    top_k_per_day: int = 5
    short_k_per_day: int | None = None
    holding_period_days: int = 5
    transaction_cost_bps: float = 10.0
    slippage_bps: float = 10.0
    validation_dates: int = 21
    portfolio_mode: str = "long_only"

    @property
    def effective_short_k(self) -> int:
        return self.short_k_per_day or self.top_k_per_day


def load_dataset(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        frame = pd.read_parquet(path)
    else:
        frame = pd.read_csv(path)
    for column in FEATURE_COLUMNS:
        if column not in frame.columns:
            frame[column] = 0.0
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.sort_values(["date", "ticker"]).reset_index(drop=True)


def train_walk_forward_models(
    dataset: pd.DataFrame,
    config: WalkForwardConfig | None = None,
) -> Dict[str, object]:
    config = config or WalkForwardConfig()
    unique_dates = sorted(dataset["date"].dt.normalize().unique())
    if len(unique_dates) < config.min_train_dates + config.test_dates + config.validation_dates:
        raise ValueError("Not enough dates for walk-forward validation.")

    model_builders = {
        "xgboost": _build_xgb_classifier,
        "logistic": _build_logistic_classifier,
    }
    fold_metrics: Dict[str, List[Dict[str, float]]] = {name: [] for name in model_builders}
    predictions: Dict[str, List[pd.DataFrame]] = {name: [] for name in model_builders}
    baseline_metrics: List[Dict[str, float]] = []
    train_end_index = config.min_train_dates + config.validation_dates

    while train_end_index + config.test_dates <= len(unique_dates):
        train_dates = unique_dates[: train_end_index - config.validation_dates]
        validation_dates = unique_dates[train_end_index - config.validation_dates : train_end_index]
        test_dates = unique_dates[train_end_index : train_end_index + config.test_dates]

        train_frame = dataset[dataset["date"].dt.normalize().isin(train_dates)]
        validation_frame = dataset[dataset["date"].dt.normalize().isin(validation_dates)]
        test_frame = dataset[dataset["date"].dt.normalize().isin(test_dates)]
        if train_frame.empty or validation_frame.empty or test_frame.empty:
            break

        xgb_model = _build_xgb_classifier(use_early_stopping=True)
        xgb_model.fit(
            train_frame[FEATURE_COLUMNS],
            train_frame["target_is_top_5d"],
            eval_set=[
                (validation_frame[FEATURE_COLUMNS], validation_frame["target_is_top_5d"])
            ],
            verbose=False,
        )
        xgb_short_model = None
        if config.portfolio_mode == "long_short":
            xgb_short_model = _build_xgb_classifier(use_early_stopping=True)
            xgb_short_model.fit(
                train_frame[FEATURE_COLUMNS],
                train_frame["target_is_bottom_5d"],
                eval_set=[
                    (validation_frame[FEATURE_COLUMNS], validation_frame["target_is_bottom_5d"])
                ],
                verbose=False,
            )
        xgb_pred = _build_prediction_frame(
            xgb_model,
            xgb_short_model,
            test_frame,
            model_name="xgboost",
        )
        predictions["xgboost"].append(xgb_pred)
        fold_metrics["xgboost"].append(_score_fold(xgb_pred, config))

        logistic_model = _build_logistic_classifier()
        logistic_model.fit(train_frame[FEATURE_COLUMNS], train_frame["target_is_top_5d"])
        logistic_short_model = None
        if config.portfolio_mode == "long_short":
            logistic_short_model = _build_logistic_classifier()
            logistic_short_model.fit(train_frame[FEATURE_COLUMNS], train_frame["target_is_bottom_5d"])
        logistic_pred = _build_prediction_frame(
            logistic_model,
            logistic_short_model,
            test_frame,
            model_name="logistic",
        )
        predictions["logistic"].append(logistic_pred)
        fold_metrics["logistic"].append(_score_fold(logistic_pred, config))

        baseline_frame = _build_baseline_prediction_frame(test_frame)
        baseline_metrics.append(_score_fold(baseline_frame, config))

        train_end_index += config.test_dates

    if not predictions["xgboost"]:
        raise ValueError("No walk-forward folds were produced.")

    final_xgb = _build_xgb_classifier(use_early_stopping=False)
    final_xgb.fit(dataset[FEATURE_COLUMNS], dataset["target_is_top_5d"], verbose=False)
    final_xgb_short = None
    if config.portfolio_mode == "long_short":
        final_xgb_short = _build_xgb_classifier(use_early_stopping=False)
        final_xgb_short.fit(dataset[FEATURE_COLUMNS], dataset["target_is_bottom_5d"], verbose=False)

    final_logistic = _build_logistic_classifier()
    final_logistic.fit(dataset[FEATURE_COLUMNS], dataset["target_is_top_5d"])
    final_logistic_short = None
    if config.portfolio_mode == "long_short":
        final_logistic_short = _build_logistic_classifier()
        final_logistic_short.fit(dataset[FEATURE_COLUMNS], dataset["target_is_bottom_5d"])

    return {
        "metrics": {
            "xgboost": _aggregate_metrics(fold_metrics["xgboost"]),
            "logistic": _aggregate_metrics(fold_metrics["logistic"]),
            "composite_baseline": _aggregate_metrics(baseline_metrics),
        },
        "fold_metrics": fold_metrics,
        "predictions": {name: pd.concat(frames, ignore_index=True) for name, frames in predictions.items()},
        "feature_importance": _feature_importance(final_xgb),
        "models": {
            "xgboost": final_xgb,
            "xgboost_short": final_xgb_short,
            "logistic": final_logistic,
            "logistic_short": final_logistic_short,
        },
    }


def evaluate_holdout_period(
    dataset: pd.DataFrame,
    train_end_date: str,
    test_start_date: str,
    test_end_date: str,
    config: WalkForwardConfig | None = None,
    initial_capital: float = 1000.0,
) -> Dict[str, object]:
    config = config or WalkForwardConfig()
    train_end = pd.Timestamp(train_end_date)
    test_start = pd.Timestamp(test_start_date)
    test_end = pd.Timestamp(test_end_date)

    train_pool = dataset[dataset["date"] <= train_end].copy()
    if train_pool.empty:
        raise ValueError("No training data available before train_end_date.")

    unique_train_dates = sorted(train_pool["date"].dt.normalize().unique())
    if len(unique_train_dates) <= config.validation_dates:
        raise ValueError("Not enough training dates for holdout validation split.")

    validation_dates = unique_train_dates[-config.validation_dates:]
    fit_dates = unique_train_dates[:-config.validation_dates]
    train_frame = train_pool[train_pool["date"].dt.normalize().isin(fit_dates)]
    validation_frame = train_pool[train_pool["date"].dt.normalize().isin(validation_dates)]
    test_frame = dataset[(dataset["date"] >= test_start) & (dataset["date"] <= test_end)].copy()

    if test_frame.empty:
        raise ValueError("No test data found inside the requested holdout window.")

    xgb_model = _build_xgb_classifier(use_early_stopping=True)
    xgb_model.fit(
        train_frame[FEATURE_COLUMNS],
        train_frame["target_is_top_5d"],
        eval_set=[(validation_frame[FEATURE_COLUMNS], validation_frame["target_is_top_5d"])],
        verbose=False,
    )
    xgb_short_model = None
    if config.portfolio_mode == "long_short":
        xgb_short_model = _build_xgb_classifier(use_early_stopping=True)
        xgb_short_model.fit(
            train_frame[FEATURE_COLUMNS],
            train_frame["target_is_bottom_5d"],
            eval_set=[(validation_frame[FEATURE_COLUMNS], validation_frame["target_is_bottom_5d"])],
            verbose=False,
        )
    logistic_model = _build_logistic_classifier()
    logistic_model.fit(train_frame[FEATURE_COLUMNS], train_frame["target_is_top_5d"])
    logistic_short_model = None
    if config.portfolio_mode == "long_short":
        logistic_short_model = _build_logistic_classifier()
        logistic_short_model.fit(train_frame[FEATURE_COLUMNS], train_frame["target_is_bottom_5d"])

    xgb_pred = _build_prediction_frame(xgb_model, xgb_short_model, test_frame, model_name="xgboost")
    logistic_pred = _build_prediction_frame(logistic_model, logistic_short_model, test_frame, model_name="logistic")
    baseline_pred = _build_baseline_prediction_frame(test_frame)

    results = {}
    for name, pred_frame in {
        "xgboost": xgb_pred,
        "logistic": logistic_pred,
        "composite_baseline": baseline_pred,
    }.items():
        metrics = _score_fold(pred_frame, config)
        equity = _equity_curve(pred_frame, config, initial_capital)
        results[name] = {
            "metrics": metrics,
            "starting_capital": initial_capital,
            "ending_capital": equity[-1]["equity"] if equity else initial_capital,
            "profit_loss": (equity[-1]["equity"] - initial_capital) if equity else 0.0,
            "equity_curve": equity,
        }

    return {
        "train_end_date": train_end_date,
        "test_start_date": test_start_date,
        "test_end_date": test_end_date,
        "results": results,
    }


def save_model(model: XGBClassifier, path: str) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(output)


def load_model(path: str) -> XGBClassifier:
    model = _build_xgb_classifier(use_early_stopping=False)
    model.load_model(path)
    return model


def predict_frame(model: XGBClassifier, frame: pd.DataFrame) -> pd.Series:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(frame[FEATURE_COLUMNS])
        return pd.Series(probabilities[:, 1], index=frame.index, name="score")
    raise ValueError("Model does not support predict_proba.")


def predict_scores(model, frame: pd.DataFrame, short_model=None) -> Tuple[pd.Series, pd.Series]:
    if not hasattr(model, "predict_proba"):
        raise ValueError("Model does not support predict_proba.")
    long_probabilities = model.predict_proba(frame[FEATURE_COLUMNS])
    long_scores = pd.Series(long_probabilities[:, 1], index=frame.index, name="long_score")
    if short_model is not None and hasattr(short_model, "predict_proba"):
        short_probabilities = short_model.predict_proba(frame[FEATURE_COLUMNS])
        short_scores = pd.Series(short_probabilities[:, 1], index=frame.index, name="short_score")
    else:
        short_scores = pd.Series(1.0 - long_scores, index=frame.index, name="short_score")
    return long_scores, short_scores


def _build_xgb_classifier(use_early_stopping: bool) -> XGBClassifier:
    kwargs = dict(
        objective="binary:logistic",
        n_estimators=150,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.7,
        colsample_bytree=0.7,
        min_child_weight=8,
        gamma=1.0,
        reg_alpha=1.0,
        reg_lambda=3.0,
        random_state=42,
        eval_metric="logloss",
    )
    if use_early_stopping:
        kwargs["early_stopping_rounds"] = 25
    return XGBClassifier(**kwargs)


def _build_logistic_classifier() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("logistic", LogisticRegression(max_iter=2000)),
        ]
    )


def _build_prediction_frame(long_model, short_model, test_frame: pd.DataFrame, model_name: str) -> pd.DataFrame:
    fold_pred = test_frame[
        [
            "date",
            "ticker",
            "future_return_5d",
            "target_bucket_5d",
            "target_is_top_5d",
            "target_is_bottom_5d",
        ]
    ].copy()
    long_probabilities = long_model.predict_proba(test_frame[FEATURE_COLUMNS])
    fold_pred["score"] = long_probabilities[:, 1]
    fold_pred["long_score"] = fold_pred["score"]
    fold_pred["predicted_top"] = (fold_pred["long_score"] >= 0.5).astype(int)
    if short_model is not None:
        short_probabilities = short_model.predict_proba(test_frame[FEATURE_COLUMNS])
        fold_pred["short_score"] = short_probabilities[:, 1]
        fold_pred["predicted_bottom"] = (fold_pred["short_score"] >= 0.5).astype(int)
    else:
        fold_pred["short_score"] = 1.0 - fold_pred["long_score"]
        fold_pred["predicted_bottom"] = 0
    fold_pred["model"] = model_name
    return fold_pred


def _composite_baseline_score(frame: pd.DataFrame) -> pd.Series:
    momentum = frame["daily_return_20d"].rank(pct=True)
    relative_strength = frame["spy_relative_strength_20d"].rank(pct=True)
    quality = frame["is_above_sma_50"] + frame["is_above_sma_200"]
    return (0.4 * momentum) + (0.4 * relative_strength) + (0.2 * quality.rank(pct=True))


def _build_baseline_prediction_frame(test_frame: pd.DataFrame) -> pd.DataFrame:
    baseline_frame = test_frame[
        [
            "date",
            "ticker",
            "future_return_5d",
            "target_bucket_5d",
            "target_is_top_5d",
            "target_is_bottom_5d",
        ]
    ].copy()
    baseline_frame["score"] = _composite_baseline_score(test_frame)
    baseline_frame["long_score"] = baseline_frame["score"].rank(pct=True, method="first")
    baseline_frame["short_score"] = 1.0 - baseline_frame["long_score"]
    baseline_frame["predicted_top"] = (baseline_frame["long_score"] >= 0.7).astype(int)
    baseline_frame["predicted_bottom"] = (baseline_frame["short_score"] >= 0.7).astype(int)
    baseline_frame["model"] = "composite_baseline"
    return baseline_frame


def _score_fold(predictions: pd.DataFrame, config: WalkForwardConfig) -> Dict[str, float]:
    y_true = predictions["target_is_top_5d"].to_numpy()
    top_precision = _top_k_precision(predictions, config.top_k_per_day)
    direction_accuracy = _direction_accuracy(predictions, config)
    binary_accuracy = float(np.mean(y_true == predictions["predicted_top"].to_numpy()))
    loss = float(log_loss(y_true, np.clip(predictions["long_score"].to_numpy(), 1e-6, 1 - 1e-6)))
    metrics = {
        "binary_accuracy": binary_accuracy,
        "top_k_precision": top_precision,
        "direction_accuracy": direction_accuracy,
        "log_loss": loss,
    }
    if config.portfolio_mode == "long_short":
        short_true = predictions["target_is_bottom_5d"].to_numpy()
        metrics["bottom_k_precision"] = _bottom_k_precision(predictions, config.effective_short_k)
        metrics["short_binary_accuracy"] = float(np.mean(short_true == predictions["predicted_bottom"].to_numpy()))
        metrics["short_log_loss"] = float(
            log_loss(short_true, np.clip(predictions["short_score"].to_numpy(), 1e-6, 1 - 1e-6))
        )
    portfolio_metrics = _run_portfolio_backtest(predictions, config)
    return {**metrics, **portfolio_metrics}


def _direction_accuracy(predictions: pd.DataFrame, config: WalkForwardConfig) -> float:
    actual_direction = (predictions["future_return_5d"] > 0).astype(int).to_numpy()
    if config.portfolio_mode == "long_short":
        predicted_direction = (predictions["long_score"] >= predictions["short_score"]).astype(int).to_numpy()
    else:
        predicted_direction = (predictions["long_score"] > 0.5).astype(int).to_numpy()
    return float(np.mean(actual_direction == predicted_direction))


def _top_k_precision(predictions: pd.DataFrame, top_k_per_day: int) -> float:
    precisions = []
    for _, date_frame in _iter_rebalance_frames(predictions, holding_period_days=1):
        ranked = date_frame.sort_values("long_score", ascending=False).head(top_k_per_day)
        if ranked.empty:
            continue
        precisions.append(float(ranked["target_is_top_5d"].mean()))
    return float(np.mean(precisions)) if precisions else 0.0


def _bottom_k_precision(predictions: pd.DataFrame, short_k_per_day: int) -> float:
    precisions = []
    for _, date_frame in _iter_rebalance_frames(predictions, holding_period_days=1):
        ranked = date_frame.sort_values("short_score", ascending=False).head(short_k_per_day)
        if ranked.empty:
            continue
        precisions.append(float(ranked["target_is_bottom_5d"].mean()))
    return float(np.mean(precisions)) if precisions else 0.0


def _run_portfolio_backtest(predictions: pd.DataFrame, config: WalkForwardConfig) -> Dict[str, float]:
    portfolio_returns = []
    previous_holdings: set[str] = set()
    turnover_values = []
    cost_rate = (config.transaction_cost_bps + config.slippage_bps) / 10000.0

    for _, date_frame in _iter_rebalance_frames(predictions, config.holding_period_days):
        longs = date_frame.sort_values("long_score", ascending=False).head(config.top_k_per_day)
        long_holdings = {f"L:{ticker}" for ticker in longs["ticker"]}
        long_return = float(longs["future_return_5d"].mean()) if not longs.empty else 0.0

        if config.portfolio_mode == "long_short":
            shorts = date_frame.sort_values("short_score", ascending=False).head(config.effective_short_k)
            short_holdings = {f"S:{ticker}" for ticker in shorts["ticker"]}
            short_return = float((-shorts["future_return_5d"]).mean()) if not shorts.empty else 0.0
            holdings = long_holdings | short_holdings
            gross_return = 0.5 * long_return + 0.5 * short_return
        else:
            shorts = pd.DataFrame(columns=date_frame.columns)
            holdings = long_holdings
            gross_return = long_return

        if previous_holdings:
            incoming = holdings - previous_holdings
            outgoing = previous_holdings - holdings
            turnover = (len(incoming) + len(outgoing)) / max(len(previous_holdings), 1)
        else:
            turnover = 1.0 if holdings else 0.0

        net_return = gross_return - (turnover * cost_rate)
        portfolio_returns.append(net_return)
        turnover_values.append(turnover)
        previous_holdings = holdings

    if not portfolio_returns:
        return {
            "portfolio_mean_return": 0.0,
            "portfolio_cumulative_return": 0.0,
            "portfolio_turnover": 0.0,
            "portfolio_sharpe_like": 0.0,
        }

    returns = np.array(portfolio_returns, dtype=float)
    cumulative = float(np.prod(1.0 + returns) - 1.0)
    avg_turnover = float(np.mean(turnover_values))
    sharpe_like = float(np.mean(returns) / np.std(returns)) if np.std(returns) > 0 else 0.0
    return {
        "portfolio_mean_return": float(np.mean(returns)),
        "portfolio_cumulative_return": cumulative,
        "portfolio_turnover": avg_turnover,
        "portfolio_sharpe_like": sharpe_like,
    }


def _equity_curve(predictions: pd.DataFrame, config: WalkForwardConfig, initial_capital: float) -> List[Dict[str, float]]:
    equity = initial_capital
    previous_holdings: set[str] = set()
    curve: List[Dict[str, float]] = []
    cost_rate = (config.transaction_cost_bps + config.slippage_bps) / 10000.0

    for date, date_frame in _iter_rebalance_frames(predictions, config.holding_period_days):
        longs = date_frame.sort_values("long_score", ascending=False).head(config.top_k_per_day)
        long_holdings = {f"L:{ticker}" for ticker in longs["ticker"]}
        long_return = float(longs["future_return_5d"].mean()) if not longs.empty else 0.0

        if config.portfolio_mode == "long_short":
            shorts = date_frame.sort_values("short_score", ascending=False).head(config.effective_short_k)
            short_holdings = {f"S:{ticker}" for ticker in shorts["ticker"]}
            short_return = float((-shorts["future_return_5d"]).mean()) if not shorts.empty else 0.0
            holdings = long_holdings | short_holdings
            gross_return = 0.5 * long_return + 0.5 * short_return
        else:
            shorts = pd.DataFrame(columns=date_frame.columns)
            holdings = long_holdings
            gross_return = long_return

        if previous_holdings:
            incoming = holdings - previous_holdings
            outgoing = previous_holdings - holdings
            turnover = (len(incoming) + len(outgoing)) / max(len(previous_holdings), 1)
        else:
            turnover = 1.0 if holdings else 0.0

        net_return = gross_return - (turnover * cost_rate)
        equity *= (1.0 + net_return)
        curve.append(
            {
                "date": pd.Timestamp(date).strftime("%Y-%m-%d"),
                "equity": float(equity),
                "net_return": float(net_return),
                "turnover": float(turnover),
                "long_count": int(longs.shape[0]),
                "short_count": int(shorts.shape[0]),
            }
        )
        previous_holdings = holdings

    return curve


def _iter_rebalance_frames(
    predictions: pd.DataFrame,
    holding_period_days: int,
):
    unique_dates = sorted(predictions["date"].drop_duplicates())
    step = max(int(holding_period_days), 1)
    for date in unique_dates[::step]:
        yield date, predictions[predictions["date"] == date]


def _aggregate_metrics(fold_metrics: List[Dict[str, float]]) -> Dict[str, float]:
    keys = fold_metrics[0].keys()
    return {key: float(np.mean([fold[key] for fold in fold_metrics])) for key in keys}


def _feature_importance(model: XGBClassifier) -> Dict[str, float]:
    scores = model.feature_importances_
    return {
        feature: float(score)
        for feature, score in sorted(zip(FEATURE_COLUMNS, scores), key=lambda item: item[1], reverse=True)
    }
