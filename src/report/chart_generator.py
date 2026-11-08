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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle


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
        predicted_n1_price: Optional[float],
        predicted_dir: str,
    ) -> Path:
        """
        Creates a 2-row multi-panel chart:
        - Top panel: OHLC candlesticks with Support/Resistance lines and an optional n+1 forecast.
        - Bottom panel: Hourly social sentiment polarity histogram.
        """
        fig, (ax_price, ax_sent) = plt.subplots(
            2, 1, figsize=(7.5, 1.65), dpi=200, gridspec_kw={"height_ratios": [2.3, 0.7]}
        )

        dates = df.index.to_pydatetime()
        date_nums = mdates.date2num(dates)
        opens = df["Open"].to_numpy(dtype=float)
        highs = df["High"].to_numpy(dtype=float)
        lows = df["Low"].to_numpy(dtype=float)
        closes = df["Close"].to_numpy(dtype=float)
        spacing = float(np.median(np.diff(date_nums))) if len(date_nums) > 1 else 1.0 / 24.0
        candle_width = max(spacing * 0.62, 0.001)
        price_span = max(float(np.max(highs) - np.min(lows)), abs(float(closes[-1])) * 1e-6)
        minimum_body = price_span * 0.002

        # 1. Candlesticks: wick shows the high/low; body shows open/close.
        for x, open_price, high, low, close in zip(date_nums, opens, highs, lows, closes):
            color = "#16a34a" if close >= open_price else "#dc2626"
            ax_price.vlines(x, low, high, color=color, linewidth=0.45, zorder=2)
            body_bottom = min(open_price, close)
            body_height = abs(close - open_price)
            if body_height < minimum_body:
                body_height = minimum_body
                body_bottom = max(low, min(body_bottom - minimum_body / 2.0, high - minimum_body))
            ax_price.add_patch(Rectangle(
                (x - candle_width / 2.0, body_bottom), candle_width, body_height,
                facecolor=color, edgecolor=color, linewidth=0.35, zorder=3,
            ))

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
        if predicted_n1_price is not None and np.isfinite(predicted_n1_price):
            ax_price.scatter(
                [next_date],
                [predicted_n1_price],
                color="#2563eb" if predicted_dir == "UP" else "#d97706",
                s=60,
                zorder=5,
                label=f"n+1 Target: {predicted_n1_price:.2f} ({predicted_dir})",
            )
        else:
            ax_price.text(
                0.99, 0.03, "Forecast withheld: insufficient validated history",
                transform=ax_price.transAxes, ha="right", va="bottom", fontsize=6,
                color="#92400e",
            )

        ax_price.set_title(
            f"{asset_name} ({ticker}) - Price, S/R Levels & Sentiment",
            fontsize=7,
            fontweight="bold",
            pad=2,
        )
        ax_price.set_ylabel("Price", fontsize=5)
        ax_price.legend(
            handles=[
                Patch(facecolor="#16a34a", edgecolor="#16a34a", label="Up candle"),
                Patch(facecolor="#dc2626", edgecolor="#dc2626", label="Down candle"),
                Line2D([], [], color="#16a34a", linestyle="--", label=f"Support: {support:.2f}"),
                Line2D([], [], color="#dc2626", linestyle="--", label=f"Resistance: {resistance:.2f}"),
            ],
            loc="upper left", fontsize=4, framealpha=0.85,
        )
        ax_price.tick_params(axis="both", labelsize=4)

        # 4. Bottom Panel: Sentiment Bars
        if "sentiment_weighted" in df.columns:
            sent_vals = df["sentiment_weighted"].values
            colors = ["#16a34a" if s >= 0 else "#dc2626" for s in sent_vals]
            ax_sent.bar(dates, sent_vals, width=0.03, color=colors, alpha=0.85)
        ax_sent.axhline(0, color="#9ca3af", linewidth=0.8, linestyle=":")
        ax_sent.set_ylabel("Sent.", fontsize=5)
        ax_sent.set_ylim(-1.0, 1.0)
        ax_sent.tick_params(axis="both", labelsize=4)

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
