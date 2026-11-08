"""
Financial Chart Generator.
Creates vector plots with candlesticks, support/resistance levels, and sentiment subplots.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple
import matplotlib
matplotlib.use("Agg") # Headless backend for reliable server/CLI generation
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class ChartGenerator:
    """Generates institutional-grade equity price, S/R, and sentiment charts."""

    def __init__(self, output_dir: str = "outputs/charts"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # Clean styling
        plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    def generate_ticker_chart(
        self,
        ticker: str,
        asset_name: str,
        df: pd.DataFrame,
        support: float,
        resistance: float,
        predicted_n1_price: float,
        predicted_dir: str,
    ) -> Path:
        """
        Creates a 2-row multi-panel chart:
        - Top panel: Price trend with Support (green dashed) and Resistance (red dashed) lines + n+1 forecast.
        - Bottom panel: Hourly social sentiment polarity histogram.
        """
        fig, (ax_price, ax_sent) = plt.subplots(
            2, 1, figsize=(7.5, 3.8), dpi=200, gridspec_kw={"height_ratios": [2.8, 1.2]}
        )

        dates = df.index.to_pydatetime()
        close = df["Close"].values

        # 1. Price Line
        ax_price.plot(dates, close, color="#1f2937", linewidth=1.5, label=f"{ticker} Close")
        ax_price.fill_between(dates, close, alpha=0.08, color="#2563eb")

        # 2. Support & Resistance Lines
        ax_price.axhline(
            y=support, color="#16a34a", linestyle="--", linewidth=1.2, label=f"Support: {support:.2f}"
        )
        ax_price.axhline(
            y=resistance, color="#dc2626", linestyle="--", linewidth=1.2, label=f"Resistance: {resistance:.2f}"
        )

        # 3. Forecast Target Marker
        last_date = dates[-1]
        next_date = last_date + pd.Timedelta(hours=1)
        ax_price.scatter(
            [next_date],
            [predicted_n1_price],
            color="#2563eb" if predicted_dir == "UP" else "#d97706",
            s=60,
            zorder=5,
            label=f"n+1 Target: {predicted_n1_price:.2f} ({predicted_dir})",
        )

        ax_price.set_title(
            f"{asset_name} ({ticker}) — Price, S/R Levels & Sentiment",
            fontsize=10,
            fontweight="bold",
            pad=6,
        )
        ax_price.set_ylabel("Price", fontsize=8)
        ax_price.legend(loc="upper left", fontsize=7, framealpha=0.85)
        ax_price.tick_params(axis="both", labelsize=7)

        # 4. Bottom Panel: Sentiment Bars
        if "sentiment_weighted" in df.columns:
            sent_vals = df["sentiment_weighted"].values
            colors = ["#16a34a" if s >= 0 else "#dc2626" for s in sent_vals]
            ax_sent.bar(dates, sent_vals, width=0.03, color=colors, alpha=0.85)
        ax_sent.axhline(0, color="#9ca3af", linewidth=0.8, linestyle=":")
        ax_sent.set_ylabel("Sentiment", fontsize=8)
        ax_sent.set_ylim(-1.0, 1.0)
        ax_sent.tick_params(axis="both", labelsize=7)

        # Date formatting
        ax_sent.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %Hh"))
        plt.setp(ax_price.get_xticklabels(), visible=False)
        plt.setp(ax_sent.get_xticklabels(), rotation=20, ha="right")

        plt.tight_layout()
        chart_path = self.output_dir / f"{ticker.replace('.', '_')}_chart.png"
        plt.savefig(chart_path, bbox_inches="tight")
        plt.close(fig)

        return chart_path

    def generate_feature_importance_chart(self, importances: Dict[str, float]) -> Path:
        """Generates a horizontal bar chart displaying feature importance."""
        fig, ax = plt.subplots(figsize=(6.5, 3.2), dpi=200)

        # Sort features by importance
        sorted_items = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:8]
        labels = [item[0].replace("_", " ").title() for item in sorted_items]
        values = [item[1] for item in sorted_items]

        y_pos = np.arange(len(labels))
        colors = ["#2563eb" if "sentiment" in l.lower() or "social" in l.lower() else "#64748b" for l in labels]

        ax.barh(y_pos, values, align="center", color=colors, alpha=0.88)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()  # top feature on top
        ax.set_xlabel("Relative Predictive Weight", fontsize=8)
        ax.set_title("Alternative Data vs Technical Feature Weights", fontsize=10, fontweight="bold")
        ax.tick_params(axis="x", labelsize=7)

        plt.tight_layout()
        chart_path = self.output_dir / "feature_importance.png"
        plt.savefig(chart_path, bbox_inches="tight")
        plt.close(fig)

        return chart_path
