"""
Support & Resistance Level Extraction Module.
Detects price reaction zones using local extrema and pivot points.
"""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy.signal import argrelextrema


class SupportResistanceExtractor:
    """Calculates key liquidity and reaction levels (Support & Resistance)."""

    def __init__(self, cluster_threshold_pct: float = 0.008):
        self.cluster_threshold_pct = cluster_threshold_pct

    def extract_levels(
        self, df: pd.DataFrame, order: int = 4
    ) -> Tuple[float, float, List[float], List[float]]:
        """
        Extracts primary Support, primary Resistance, and all clustered historical reaction levels.
        
        Args:
            df: OHLCV DataFrame with High, Low, Close
            order: Window order for peak detection
            
        Returns:
            Tuple of (primary_support, primary_resistance, all_supports, all_resistances)
        """
        if len(df) < 10:
            # Fallback for very small datasets
            curr = float(df["Close"].iloc[-1])
            return round(curr * 0.98, 2), round(curr * 1.02, 2), [curr * 0.98], [curr * 1.02]

        current_price = float(df["Close"].iloc[-1])
        highs = df["High"].values
        lows = df["Low"].values

        # Find local peaks (resistance candidates)
        max_idx = argrelextrema(highs, np.greater, order=order)[0]
        peak_levels = highs[max_idx].tolist()

        # Find local troughs (support candidates)
        min_idx = argrelextrema(lows, np.less, order=order)[0]
        trough_levels = lows[min_idx].tolist()

        # Add recent High and Low as baseline extrema
        peak_levels.append(float(np.max(highs)))
        trough_levels.append(float(np.min(lows)))

        # Cluster nearby levels
        supports = self._cluster_levels(trough_levels)
        resistances = self._cluster_levels(peak_levels)

        # Primary support is the highest support level strictly below current price
        valid_supports = [s for s in supports if s < current_price]
        if valid_supports:
            primary_support = max(valid_supports)
        else:
            primary_support = current_price * 0.975 # 2.5% below if at lookback low

        # Primary resistance is the lowest resistance level strictly above current price
        valid_resistances = [r for r in resistances if r > current_price]
        if valid_resistances:
            primary_resistance = min(valid_resistances)
        else:
            primary_resistance = current_price * 1.025 # 2.5% above if at lookback high

        return (
            float(round(primary_support, 2)),
            float(round(primary_resistance, 2)),
            [float(round(s, 2)) for s in sorted(supports)],
            [float(round(r, 2)) for r in sorted(resistances)],
        )

    def _cluster_levels(self, raw_levels: List[float]) -> List[float]:
        """Merges levels that are within cluster_threshold_pct of each other."""
        if not raw_levels:
            return []
        sorted_levels = sorted(raw_levels)
        clusters = []
        current_cluster = [sorted_levels[0]]

        for lvl in sorted_levels[1:]:
            ref = np.mean(current_cluster)
            if abs(lvl - ref) / ref <= self.cluster_threshold_pct:
                current_cluster.append(lvl)
            else:
                clusters.append(float(np.mean(current_cluster)))
                current_cluster = [lvl]
        if current_cluster:
            clusters.append(float(np.mean(current_cluster)))
        return clusters
