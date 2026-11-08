"""
Predictive Model for n+1 Price and Forward Return Forecasting.
Trains an alternative-data boosted model to forecast forward asset movement.
"""

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor


class SentimentPricePredictor:
    """Predicts n+1 price and return using technical and alternative sentiment features."""

    def __init__(self):
        self.model = GradientBoostingRegressor(
            n_estimators=60,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.85,
            random_state=42,
        )
        self.feature_cols = [
            "return_1h",
            "volatility_5h",
            "rsi_14",
            "macd_histogram",
            "volume_ratio",
            "volume_delta_ratio",
            "dist_to_support",
            "dist_to_resistance",
            "social_mentions",
            "sentiment_mean",
            "sentiment_weighted",
            "sentiment_dispersion",
            "bull_bear_ratio",
            "social_volume_spike",
            "news_sentiment",
        ]

    def prepare_matrices(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """Cleans feature rows, drops NaN targets, and extracts X and y arrays."""
        valid_df = df.dropna(subset=self.feature_cols + ["target_return_1h"]).copy()
        X = valid_df[self.feature_cols].values
        y = valid_df["target_return_1h"].values
        return X, y, valid_df

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Fits the regression model on historical out-of-sample training features."""
        self.model.fit(X_train, y_train)

    def predict_return(self, X: np.ndarray) -> np.ndarray:
        """Predicts forward log return r_{t+1}."""
        return self.model.predict(X)

    def predict_next_price(self, current_price: float, latest_features_df: pd.DataFrame) -> Tuple[float, float, str]:
        """
        Generates the single-step n+1 price prediction for the very latest market bar.
        
        Returns:
            Tuple of (predicted_price_n1, predicted_return_pct, predicted_direction)
        """
        latest_row = latest_features_df[self.feature_cols].iloc[-1:].values
        pred_return = float(self.model.predict(latest_row)[0])
        pred_price = float(round(current_price * np.exp(pred_return), 2))
        direction = "UP" if pred_return > 0 else "DOWN"
        return pred_price, round(pred_return * 100.0, 3), direction

    def get_feature_importances(self) -> Dict[str, float]:
        """Returns relative importance of technical vs sentiment features."""
        if hasattr(self.model, "feature_importances_"):
            imps = self.model.feature_importances_
            return {
                col: float(round(imp, 4))
                for col, imp in zip(self.feature_cols, imps)
            }
        return {col: 1.0 / len(self.feature_cols) for col in self.feature_cols}
