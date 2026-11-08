"""Expanding-window out-of-sample validation and benchmark diagnostics."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.model.predictor import SentimentPricePredictor


class ModelValidator:
    """Evaluates one ticker chronologically, then fits a forecast model."""

    def __init__(self, test_size_ratio: float = 0.25, min_samples: int = 30):
        self.test_size_ratio = test_size_ratio
        self.min_samples = min_samples

    def evaluate_ticker(
        self, ticker: str, df: pd.DataFrame
    ) -> Tuple[Optional[SentimentPricePredictor], Dict[str, Any]]:
        """Walk the test period one bar at a time with an expanding training set.

        No scores are fabricated when there is too little data. Validation
        metrics come only from predictions made before each test target existed.
        The returned predictor is refit on all eligible history for the next-bar
        forecast, after the out-of-sample scores have been recorded.
        """
        prototype = SentimentPricePredictor()
        X, y, clean_df = prototype.prepare_matrices(df)
        n_samples = len(X)
        if n_samples < self.min_samples:
            return None, {
                "ticker": ticker,
                "status": "insufficient_data",
                "n_samples": n_samples,
                "required_samples": self.min_samples,
                "feature_importance": {},
            }

        first_test = int(n_samples * (1.0 - self.test_size_ratio))
        first_test = max(first_test, 2)
        if n_samples - first_test < 2:
            return None, {
                "ticker": ticker,
                "status": "insufficient_data",
                "n_samples": n_samples,
                "required_samples": self.min_samples,
                "feature_importance": {},
            }

        predictions = []
        actuals = []
        baseline_predictions = []
        baseline_directions = []
        importance_totals = {name: 0.0 for name in prototype.feature_cols}
        evaluated_models = 0

        for test_idx in range(first_test, n_samples):
            model = SentimentPricePredictor()
            model.fit(X[:test_idx], y[:test_idx])
            predictions.append(float(model.predict_return(X[test_idx:test_idx + 1])[0]))
            actuals.append(float(y[test_idx]))
            # Persistence predicts zero return. A majority-direction comparator
            # is reported separately because zero itself has no direction.
            baseline_predictions.append(0.0)
            baseline_directions.append(int(np.mean(y[:test_idx] > 0) >= 0.5))
            for name, importance in model.get_feature_importances().items():
                importance_totals[name] += importance
            evaluated_models += 1

        y_test = np.asarray(actuals, dtype=float)
        y_pred = np.asarray(predictions, dtype=float)
        y_persistence = np.asarray(baseline_predictions, dtype=float)
        y_majority_direction = np.asarray(baseline_directions, dtype=int)
        actual_direction = (y_test > 0).astype(int)
        model_direction = (y_pred > 0).astype(int)

        model_mae = float(mean_absolute_error(y_test, y_pred))
        persistence_mae = float(mean_absolute_error(y_test, y_persistence))
        model_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        persistence_rmse = float(np.sqrt(mean_squared_error(y_test, y_persistence)))
        model_ic = (
            float(np.corrcoef(y_test, y_pred)[0, 1])
            if np.std(y_test) > 0 and np.std(y_pred) > 0
            else None
        )
        strategy_returns = np.sign(y_pred) * y_test
        sharpe = float(np.mean(strategy_returns) / (np.std(strategy_returns, ddof=1) + 1e-12)) if len(strategy_returns) > 1 else float("nan")

        metrics = {
            "ticker": ticker,
            "status": "validated",
            "train_samples_initial": first_test,
            "test_samples": len(y_test),
            "walk_forward_steps": len(y_test),
            "model_hit_rate_pct": float(np.mean(actual_direction == model_direction) * 100.0),
            "majority_direction_baseline_hit_rate_pct": float(np.mean(actual_direction == y_majority_direction) * 100.0),
            "model_mae": model_mae,
            "persistence_mae": persistence_mae,
            "model_rmse": model_rmse,
            "persistence_rmse": persistence_rmse,
            "model_ic": model_ic,
            "strategy_sharpe_ratio_per_bar": sharpe,
            "feature_importance": {
                name: value / evaluated_models for name, value in importance_totals.items()
            } if evaluated_models else {},
        }

        # Fit the forecast model on all known observations only after validation.
        forecast_model = SentimentPricePredictor()
        forecast_model.fit(X, y)
        return forecast_model, metrics
