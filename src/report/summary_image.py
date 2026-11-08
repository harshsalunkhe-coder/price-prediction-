"""
Summary Image Builder (outputs/summary.png).
Creates a high-resolution executive graphic of the visual report to embed directly into GitHub README.md.
"""

from pathlib import Path
from typing import Any, Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from textwrap import shorten


class SummaryImageBuilder:
    """Renders a standalone visual dashboard image for instant README preview."""

    def __init__(self, output_path: str = "outputs/summary.png"):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _format_price(value: float) -> str:
        return f"{value:,.0f}" if abs(value) >= 10000 else f"{value:,.2f}"

    def build_summary_image(
        self,
        hk_summaries: List[Dict[str, Any]],
        kr_summaries: List[Dict[str, Any]],
        overall_metrics: Dict[str, Any],
    ) -> Path:
        """Draws a clean, publication-ready dashboard image."""
        fig = plt.figure(figsize=(14, 8), dpi=200, facecolor="#0f172a")

        # Title & Subtitle Banner
        fig.text(0.04, 0.94, "CROWDWISDOM MULTI-ASSET SENTIMENT PREDICTION AGENT", fontsize=16, fontweight="bold", color="#f8fafc")
        fig.text(0.04, 0.905, "Hong Kong (HKEX) & South Korea (KRX) Public Sentiment & n+1 Price Forecasts", fontsize=10, color="#94a3b8")
        coverage_complete = len(hk_summaries) == 5 and len(kr_summaries) == 5 and all(
            int(item.get("social_sources_with_aligned_posts", 0) or 0) >= 2
            and item.get("news_data_status") == "available"
            and item.get("sentiment_scoring_status") == "complete"
            and int(item.get("validation_test_samples", 0) or 0) > 0
            for item in hk_summaries + kr_summaries
        )
        if not coverage_complete:
            fig.text(
                0.04, 0.875,
                "DRAFT - COVERAGE OR SCORING INCOMPLETE - DO NOT SUBMIT",
                fontsize=9, fontweight="bold", color="#fca5a5",
            )

        # 1. HKEX Table Subplot (Top Left)
        ax_hk = fig.add_axes([0.04, 0.44, 0.44, 0.36])
        ax_hk.axis("off")
        ax_hk.set_title("Hang Seng (HKEX) - Ranked by Signal Volume & Sentiment", fontsize=11, fontweight="bold", color="#38bdf8", pad=8, loc="left")

        hk_sorted = sorted(
            hk_summaries,
            key=lambda x: (x["total_social_mentions"], x.get("weighted_sentiment") if x.get("weighted_sentiment") is not None else -2),
            reverse=True,
        )
        hk_headers = ["Ticker", "Name", "Price", "Items / Src", "Sentiment", "Dir", "n+1 Target"]
        hk_rows = []
        for s in hk_sorted:
            hk_rows.append([
                s["ticker"],
                shorten(s["asset_name"], width=12, placeholder="..."),
                self._format_price(s["current_price"]),
                f"{s['total_social_mentions']} / {s.get('social_sources_with_posts', 0)}/{s.get('social_sources_expected', 0)}",
                f"{s['weighted_sentiment']:+.2f}" if s.get("weighted_sentiment") is not None else "N/A",
                "N/A" if s.get("weighted_sentiment") is None else s["direction"],
                self._format_price(s["pred_n1_price"]) if s.get("pred_n1_price") is not None else "N/A",
            ])
        if not hk_rows:
            hk_rows = [["—", "No ticker data", "—", "—", "—", "—", "—"]]

        table_hk = ax_hk.table(
            cellText=hk_rows,
            colLabels=hk_headers,
            colWidths=[0.16, 0.18, 0.12, 0.15, 0.13, 0.12, 0.14],
            loc="center",
            cellLoc="center",
        )
        table_hk.auto_set_font_size(False)
        table_hk.set_fontsize(8)
        table_hk.scale(1.0, 1.45)
        for (row, col), cell in table_hk.get_celld().items():
            cell.set_edgecolor("#334155")
            if row == 0:
                cell.set_facecolor("#1e293b")
                cell.get_text().set_color("#f1f5f9")
                cell.get_text().set_weight("bold")
            else:
                cell.set_facecolor("#0f172a" if row % 2 == 0 else "#1e293b")
                txt = cell.get_text().get_text()
                if "BULL" in txt or "+" in txt:
                    cell.get_text().set_color("#4ade80")
                elif "BEAR" in txt or "-" in txt:
                    cell.get_text().set_color("#f87171")
                else:
                    cell.get_text().set_color("#cbd5e1")

        # 2. KRX Table Subplot (Top Right)
        ax_kr = fig.add_axes([0.52, 0.44, 0.44, 0.36])
        ax_kr.axis("off")
        ax_kr.set_title("South Korea (KRX) - Ranked by Signal Volume & Sentiment", fontsize=11, fontweight="bold", color="#38bdf8", pad=8, loc="left")

        kr_sorted = sorted(
            kr_summaries,
            key=lambda x: (x["total_social_mentions"], x.get("weighted_sentiment") if x.get("weighted_sentiment") is not None else -2),
            reverse=True,
        )
        kr_rows = []
        for s in kr_sorted:
            kr_rows.append([
                s["ticker"],
                shorten(s["asset_name"], width=12, placeholder="..."),
                self._format_price(s["current_price"]),
                f"{s['total_social_mentions']} / {s.get('social_sources_with_posts', 0)}/{s.get('social_sources_expected', 0)}",
                f"{s['weighted_sentiment']:+.2f}" if s.get("weighted_sentiment") is not None else "N/A",
                "N/A" if s.get("weighted_sentiment") is None else s["direction"],
                self._format_price(s["pred_n1_price"]) if s.get("pred_n1_price") is not None else "N/A",
            ])
        if not kr_rows:
            kr_rows = [["—", "No ticker data", "—", "—", "—", "—", "—"]]

        table_kr = ax_kr.table(
            cellText=kr_rows,
            colLabels=hk_headers,
            colWidths=[0.16, 0.18, 0.12, 0.15, 0.13, 0.12, 0.14],
            loc="center",
            cellLoc="center",
        )
        table_kr.auto_set_font_size(False)
        table_kr.set_fontsize(8)
        table_kr.scale(1.0, 1.45)
        for (row, col), cell in table_kr.get_celld().items():
            cell.set_edgecolor("#334155")
            if row == 0:
                cell.set_facecolor("#1e293b")
                cell.get_text().set_color("#f1f5f9")
                cell.get_text().set_weight("bold")
            else:
                cell.set_facecolor("#0f172a" if row % 2 == 0 else "#1e293b")
                txt = cell.get_text().get_text()
                if "BULL" in txt or "+" in txt:
                    cell.get_text().set_color("#4ade80")
                elif "BEAR" in txt or "-" in txt:
                    cell.get_text().set_color("#f87171")
                else:
                    cell.get_text().set_color("#cbd5e1")

        # 3. Sentiment Bar Distribution (Bottom Left)
        ax_bar = fig.add_axes([0.08, 0.12, 0.40, 0.28])
        ax_bar.set_facecolor("#1e293b")
        scored_rows = [s for s in hk_sorted + kr_sorted if s.get("weighted_sentiment") is not None]
        all_tickers = [s["ticker"].split(".")[0] for s in scored_rows]
        all_sents = [s["weighted_sentiment"] for s in scored_rows]
        colors = ["#4ade80" if v >= 0 else "#f87171" for v in all_sents]
        if all_sents:
            ax_bar.bar(all_tickers, all_sents, color=colors, alpha=0.9, width=0.6)
            ax_bar.axhline(0, color="#64748b", linestyle="--", linewidth=0.8)
        else:
            ax_bar.set_xticks([])
            ax_bar.set_yticks([])
            ax_bar.grid(False)
            ax_bar.text(0.5, 0.5, "No dated public sentiment records available", transform=ax_bar.transAxes, ha="center", va="center", color="#cbd5e1")
        ax_bar.set_title("Cross-Asset Sentiment Polarity (10-Day Window)", color="#f8fafc", fontsize=9, fontweight="bold")
        ax_bar.tick_params(axis="x", colors="#94a3b8", labelsize=7.5, rotation=30)
        ax_bar.tick_params(axis="y", colors="#94a3b8", labelsize=7.5)
        ax_bar.set_ylim(-1.0, 1.0)
        for spine in ax_bar.spines.values():
            spine.set_color("#334155")

        # 4. Out-of-Sample Performance Metric Cards (Bottom Right)
        ax_cards = fig.add_axes([0.54, 0.12, 0.42, 0.28])
        ax_cards.axis("off")
        hit_rate = overall_metrics.get("mean_hit_rate_pct")
        baseline_hit_rate = overall_metrics.get("mean_baseline_hit_rate_pct")
        m_mae = overall_metrics.get("mean_model_mae")
        n_mae = overall_metrics.get("mean_naive_mae")
        m_rmse = overall_metrics.get("mean_model_rmse")
        n_rmse = overall_metrics.get("mean_naive_rmse")
        sharpe = overall_metrics.get("mean_sharpe")

        if hit_rate is None:
            card_text = (
                "OUT-OF-SAMPLE VALIDATION\n\n"
                "  No ticker met the data and history gates for validation.\n"
                "  Two ticker-relevant public sources, dated Exa news, and minimum history are required.\n"
                "  See the PDF for the configured threshold and data status."
            )
        else:
            mae_delta = ((n_mae - m_mae) / n_mae * 100.0) if m_mae is not None and n_mae else None
            card_lines = [
                "OUT-OF-SAMPLE VALIDATION (EXPANDING WINDOW)\n\n"
                f"  • Directional hit rate:  {hit_rate:.1f}%",
                f"  • Majority baseline:     {baseline_hit_rate:.1f}%" if baseline_hit_rate is not None else "  • Majority baseline:     N/A",
                f"  • Return MAE:            {m_mae:.5f}" if m_mae is not None else "  • Return MAE:            N/A",
                f"  • Zero-return MAE:       {n_mae:.5f}" if n_mae is not None else "  • Zero-return MAE:       N/A",
                f"  • Return RMSE:           {m_rmse:.5f}" if m_rmse is not None else "  • Return RMSE:           N/A",
                f"  • Zero-return RMSE:      {n_rmse:.5f}" if n_rmse is not None else "  • Zero-return RMSE:      N/A",
            ]
            if mae_delta is not None:
                card_lines.append(f"  • MAE reduction:         {mae_delta:.1f}%")
            card_lines.append(f"  • Strategy Sharpe/bar:   {sharpe:.2f}" if sharpe is not None else "  • Strategy Sharpe/bar:   N/A")
            card_lines.append("  • Later-than-bar records excluded from historical features.")
            card_text = "\n".join(card_lines)
        ax_cards.text(
            0.05, 0.88, card_text, transform=ax_cards.transAxes,
            fontsize=9.5, color="#f1f5f9", fontfamily="monospace",
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=1.0", facecolor="#1e293b", edgecolor="#38bdf8", linewidth=1.2)
        )

        plt.savefig(self.output_path, facecolor=fig.get_facecolor(), edgecolor="none")
        plt.close(fig)
        return self.output_path
