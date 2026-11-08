"""
Executive PDF Briefing Builder.
Compiles a publication-grade quantitative research memorandum using ReportLab.
Includes ranking tables, support/resistance levels, embedded charts, and ML diagnostics.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from collections import Counter
import logging
import os
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

logger = logging.getLogger(__name__)


class PDFReportBuilder:
    """Builds an institutional research report PDF summarizing alternative sentiment and price forecasts."""

    def __init__(self, output_pdf_path: str = "outputs/sentiment_report.pdf"):
        self.output_pdf_path = Path(output_pdf_path)
        self.output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
        self.styles = getSampleStyleSheet()
        self._init_custom_styles()

    def _init_custom_styles(self):
        """Creates specialized typography styles for the financial briefing."""
        self.title_style = ParagraphStyle(
            "DocTitle",
            parent=self.styles["Heading1"],
            fontSize=18,
            leading=22,
            textColor=colors.HexColor("#0f172a"),
            spaceAfter=4,
            fontName="Helvetica-Bold",
        )
        self.subtitle_style = ParagraphStyle(
            "DocSubtitle",
            parent=self.styles["Normal"],
            fontSize=10,
            leading=13,
            textColor=colors.HexColor("#475569"),
            spaceAfter=10,
            fontName="Helvetica",
        )
        self.section_h1 = ParagraphStyle(
            "SectionH1",
            parent=self.styles["Heading2"],
            fontSize=13,
            leading=16,
            textColor=colors.HexColor("#1e3a8a"),
            spaceBefore=8,
            spaceAfter=5,
            fontName="Helvetica-Bold",
        )
        self.body_style = ParagraphStyle(
            "DocBody",
            parent=self.styles["Normal"],
            fontSize=8.5,
            leading=11.5,
            textColor=colors.HexColor("#334155"),
            fontName="Helvetica",
        )
        self.table_cell = ParagraphStyle(
            "TableCell",
            parent=self.styles["Normal"],
            fontSize=7.5,
            leading=9.5,
            fontName="Helvetica",
        )
        self.table_cell_bold = ParagraphStyle(
            "TableCellBold",
            parent=self.table_cell,
            fontName="Helvetica-Bold",
        )
        self.news_style = ParagraphStyle(
            "NewsLine",
            parent=self.body_style,
            fontSize=6,
            leading=7,
            spaceAfter=0,
        )
        self.badge_bull = ParagraphStyle(
            "BadgeBull",
            parent=self.table_cell_bold,
            textColor=colors.HexColor("#166534"),
        )
        self.badge_bear = ParagraphStyle(
            "BadgeBear",
            parent=self.table_cell_bold,
            textColor=colors.HexColor("#991b1b"),
        )
        self.badge_neut = ParagraphStyle(
            "BadgeNeut",
            parent=self.table_cell_bold,
            textColor=colors.HexColor("#475569"),
        )

    @staticmethod
    def _format_price(value: float) -> str:
        """Use whole units for high-priced KRW shares and cents for HKD shares."""
        return f"{value:,.0f}" if abs(value) >= 10000 else f"{value:,.2f}"

    def _build_ranking_table(self, ticker_summaries: List[Dict[str, Any]]) -> Table:
        """Constructs an executive table sorted by public signal volume and sentiment."""
        headers = [
            Paragraph("<b>Ticker</b>", self.table_cell_bold),
            Paragraph("<b>Asset Name</b>", self.table_cell_bold),
            Paragraph("<b>Price</b>", self.table_cell_bold),
            Paragraph("<b>Items / Src</b>", self.table_cell_bold),
            Paragraph("<b>Sentiment</b>", self.table_cell_bold),
            Paragraph("<b>Direction</b>", self.table_cell_bold),
            Paragraph("<b>Position</b>", self.table_cell_bold),
            Paragraph("<b>Support</b>", self.table_cell_bold),
            Paragraph("<b>Resistance</b>", self.table_cell_bold),
            Paragraph("<b>n+1 Target</b>", self.table_cell_bold),
        ]

        table_data = [headers]
        for s in ticker_summaries:
            dir_str = s.get("direction", "NEUTRAL")
            if dir_str == "BULLISH":
                dir_p = Paragraph(dir_str, self.badge_bull)
            elif dir_str == "BEARISH":
                dir_p = Paragraph(dir_str, self.badge_bear)
            elif dir_str == "NEUTRAL":
                dir_p = Paragraph(dir_str, self.badge_neut)
            else:
                dir_p = Paragraph("N/A", self.badge_neut)

            row = [
                Paragraph(f"<b>{s['ticker']}</b>", self.table_cell_bold),
                Paragraph(s["asset_name"][:16], self.table_cell),
                Paragraph(self._format_price(s["current_price"]), self.table_cell),
                Paragraph(
                    f"{s['total_social_mentions']} / {s.get('social_sources_with_posts', 0)}/{s.get('social_sources_expected', 0)}",
                    self.table_cell,
                ),
                Paragraph(
                    f"{s['weighted_sentiment']:+.2f}" if s.get("weighted_sentiment") is not None else "N/A",
                    self.table_cell_bold,
                ),
                dir_p,
                Paragraph(s.get("position", "HOLD"), self.table_cell_bold),
                Paragraph(self._format_price(s["support_level"]), self.table_cell),
                Paragraph(self._format_price(s["resistance_level"]), self.table_cell),
                Paragraph(
                    self._format_price(s["pred_n1_price"]) if s.get("pred_n1_price") is not None else "N/A",
                    self.table_cell_bold,
                ),
            ]
            table_data.append(row)

        col_widths = [46, 78, 58, 42, 44, 52, 48, 50, 50, 54]
        t = Table(table_data, colWidths=col_widths, repeatRows=1)
        t.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ])
        )
        return t

    def build_report(
        self,
        hk_summaries: List[Dict[str, Any]],
        kr_summaries: List[Dict[str, Any]],
        chart_paths: Dict[str, Path],
        feature_importance_path: Optional[Path],
        overall_metrics: Dict[str, Any],
    ) -> Path:
        """Assembles the full multi-page PDF document."""
        doc = SimpleDocTemplate(
            str(self.output_pdf_path),
            pagesize=letter,
            rightMargin=36,
            leftMargin=36,
            topMargin=36,
            bottomMargin=36,
        )

        elements = []
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        # ========================================================
        # PAGE 1: EXECUTIVE BRIEFING & CROSS-EXCHANGE RANKINGS
        # ========================================================
        elements.append(Paragraph("CROWDWISDOM QUANTITATIVE RESEARCH", self.subtitle_style))
        elements.append(
            Paragraph("Cross-Exchange Public Sentiment & n+1 Price Prediction Briefing", self.title_style)
        )
        meta_text = (
            f"<b>Generated:</b> {now_str} &nbsp;|&nbsp; "
            f"<b>Model:</b> Gradient Boosted Sentiment & S/R Walk-Forward &nbsp;|&nbsp; "
            f"<b>Sentiment:</b> {escape(str(overall_metrics.get('sentiment_provider', 'unknown')))} &nbsp;|&nbsp; "
            f"<b>Data Sources:</b> LIHKG, AASTOCKS, ETNet, Naver, public Telegram, Exa, yfinance"
        )
        elements.append(Paragraph(meta_text, self.body_style))
        coverage_complete = len(hk_summaries) == 5 and len(kr_summaries) == 5 and all(
            int(item.get("social_sources_with_aligned_posts", 0) or 0) >= 2
            and item.get("news_data_status") == "available"
            and item.get("sentiment_scoring_status") == "complete"
            and int(item.get("validation_test_samples", 0) or 0) > 0
            for item in hk_summaries + kr_summaries
        )
        if not coverage_complete:
            warning_style = ParagraphStyle(
                "IncompleteCoverage",
                parent=self.body_style,
                textColor=colors.HexColor("#991b1b"),
                fontName="Helvetica-Bold",
                backColor=colors.HexColor("#fee2e2"),
                borderPadding=5,
                spaceBefore=4,
                spaceAfter=6,
            )
            elements.append(
                Paragraph(
                    "DRAFT - COVERAGE OR SCORING INCOMPLETE. Do not submit as a final assessment report. "
                    "At least one ticker is missing two aligned public sources, dated Exa news, successful sentiment scoring, walk-forward test samples, or a full exchange roster.",
                    warning_style,
                )
            )
        elements.append(Spacer(1, 8))
        elements.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#1e3a8a"), spaceAfter=10))

        # Exchange 1: Hang Seng (HKEX) Table
        elements.append(Paragraph("1. Hang Seng Equities (HKEX) - Public Signal Volume & Sentiment", self.section_h1))
        # Sort by mentions desc, then sentiment desc
        hk_sorted = sorted(
            hk_summaries,
            key=lambda x: (x["total_social_mentions"], x.get("weighted_sentiment") if x.get("weighted_sentiment") is not None else -2),
            reverse=True,
        )
        elements.append(self._build_ranking_table(hk_sorted))
        elements.append(Spacer(1, 14))

        # Exchange 2: South Korea (KRX) Table
        elements.append(Paragraph("2. South Korea Equities (KRX) - Public Signal Volume & Sentiment", self.section_h1))
        kr_sorted = sorted(
            kr_summaries,
            key=lambda x: (x["total_social_mentions"], x.get("weighted_sentiment") if x.get("weighted_sentiment") is not None else -2),
            reverse=True,
        )
        elements.append(self._build_ranking_table(kr_sorted))
        elements.append(Spacer(1, 12))

        # Derived briefing text only; do not imply unobserved investor flows.
        all_ranked = hk_sorted + kr_sorted
        scored_summaries = [item for item in all_ranked if item.get("weighted_sentiment") is not None]
        bullish = max(scored_summaries, key=lambda item: item["weighted_sentiment"], default=None)
        bearish = min(scored_summaries, key=lambda item: item["weighted_sentiment"], default=None)
        callout_html = "<b>Observed data summary:</b><br/>"
        if bullish and bearish:
            callout_html += (
                f"Most positive observed sentiment: <b>{bullish['ticker']}</b> "
                f"({bullish['weighted_sentiment']:+.2f}); most negative: "
                f"<b>{bearish['ticker']}</b> ({bearish['weighted_sentiment']:+.2f}).<br/>"
            )
        else:
            callout_html += "No dated public sentiment records were available for scoring in this run.<br/>"
        validated_count = int(overall_metrics.get("validated_tickers") or 0)
        source_complete = sum(item.get("social_data_status") == "complete" for item in all_ranked)
        source_partial = sum(item.get("social_data_status") == "partial" for item in all_ranked)
        source_missing = sum(item.get("social_data_status") == "no_data" for item in all_ranked)
        scoring_failures = sum(item.get("sentiment_scoring_status") != "complete" for item in all_ranked)
        callout_html += (
            f"Public-source coverage: {source_complete} with at least two sources, {source_partial} partial, {source_missing} with no records. "
            f"Sentiment-scoring failures: {scoring_failures}. "
            f"Out-of-sample validation completed for {validated_count} ticker(s). "
            "Forecasts are withheld unless at least two ticker-relevant sources, dated Exa news, and minimum history are available."
        )
        source_states = Counter(
            status.get("status", "unknown")
            for item in all_ranked
            for status in item.get("social_source_statuses", [])
        )
        exa_states = Counter(item.get("news_collection_status", "unknown") for item in all_ranked)
        if source_states or exa_states:
            source_summary = ", ".join(f"{name}: {count}" for name, count in sorted(source_states.items())) or "not run"
            exa_summary = ", ".join(f"{name}: {count}" for name, count in sorted(exa_states.items())) or "not run"
            callout_html += (
                f"<br/><b>Public-source status:</b> {escape(source_summary)}; "
                f"Exa {escape(exa_summary)}."
            )
        callout_table = Table([[Paragraph(callout_html, self.body_style)]], colWidths=[540])
        callout_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eff6ff")),
                ("BORDER", (0, 0), (-1, -1), 1, colors.HexColor("#bfdbfe")),
                ("PADDING", (0, 0), (-1, -1), 8),
            ])
        )
        elements.append(callout_table)
        elements.append(PageBreak())

        # ========================================================
        # PAGE 2: HANG SENG (HKEX) EQUITIES DEEP DIVE (CHARTS & NEWS)
        # ========================================================
        elements.append(Paragraph("Hang Seng Equities (HKEX) - Technical Price & Sentiment", self.title_style))
        elements.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cbd5e1"), spaceAfter=10))
        if not any(item.get("news_data_status") == "available" for item in hk_sorted):
            elements.append(Paragraph("No dated Exa news was available for this exchange in the price-aligned window.", self.body_style))
            elements.append(Spacer(1, 4))

        for item in hk_sorted:
            tk = item["ticker"]
            c_path = chart_paths.get(tk)
            if c_path and Path(c_path).exists():
                elements.append(Image(str(c_path), width=7.0 * inch, height=1.42 * inch))
                news_titles = item.get("news_highlights", [])
                if news_titles:
                    news_txt = " &bull; ".join(escape(str(title)[:150]) for title in news_titles)
                    p_news = Paragraph(f"<b>Exa:</b> {news_txt}", self.news_style)
                    elements.append(Table([[p_news]], colWidths=[540]))
                elements.append(Spacer(1, 3))

        elements.append(PageBreak())

        # ========================================================
        # PAGE 3: SOUTH KOREA (KRX) EQUITIES DEEP DIVE
        # ========================================================
        elements.append(Paragraph("South Korea Equities (KRX) - Technical Price & Sentiment", self.title_style))
        elements.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cbd5e1"), spaceAfter=10))
        if not any(item.get("news_data_status") == "available" for item in kr_sorted):
            elements.append(Paragraph("No dated Exa news was available for this exchange in the price-aligned window.", self.body_style))
            elements.append(Spacer(1, 4))

        for item in kr_sorted:
            tk = item["ticker"]
            c_path = chart_paths.get(tk)
            if c_path and Path(c_path).exists():
                elements.append(Image(str(c_path), width=7.0 * inch, height=1.42 * inch))
                news_titles = item.get("news_highlights", [])
                if news_titles:
                    news_txt = " &bull; ".join(escape(str(title)[:150]) for title in news_titles)
                    p_news = Paragraph(f"<b>Exa:</b> {news_txt}", self.news_style)
                    elements.append(Table([[p_news]], colWidths=[540]))
                elements.append(Spacer(1, 3))

        elements.append(PageBreak())

        # ========================================================
        # PAGE 4: PREDICTIVE MODEL & OUT-OF-SAMPLE VALIDATION
        # ========================================================
        elements.append(Paragraph("Predictive Model Diagnostics & Out-of-Sample Validation", self.title_style))
        elements.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cbd5e1"), spaceAfter=10))

        model_intro = (
            "The n+1 forecast engine uses an <b>expanding-window validation</b>: the first 75% of eligible bars seed training, "
            "then the model is refit before each next test bar. Public sentiment and news records are assigned to the first bar at or after "
            "publication time; records later than the newest price bar are excluded from historical features. "
            f"Sentiment labels are produced by <b>{escape(str(overall_metrics.get('sentiment_provider', 'unknown')))}</b> "
            "with structured polarity, confidence, relevance, and spam fields. "
            "Return error is compared with a zero-return persistence baseline, and directional accuracy with an expanding "
            "training-period majority-direction baseline."
        )
        elements.append(Paragraph(model_intro, self.body_style))
        elements.append(Spacer(1, 10))

        # Validation Metrics Table
        diag_headers = [
            Paragraph("<b>Evaluation Metric</b>", self.table_cell_bold),
            Paragraph("<b>Trained Agent Model</b>", self.table_cell_bold),
            Paragraph("<b>Baseline</b>", self.table_cell_bold),
            Paragraph("<b>Edge / Delta</b>", self.table_cell_bold),
        ]
        hit_rate = overall_metrics.get("mean_hit_rate_pct")
        baseline_hit_rate = overall_metrics.get("mean_baseline_hit_rate_pct")
        m_mae = overall_metrics.get("mean_model_mae")
        n_mae = overall_metrics.get("mean_naive_mae")
        m_rmse = overall_metrics.get("mean_model_rmse")
        n_rmse = overall_metrics.get("mean_naive_rmse")
        sharpe = overall_metrics.get("mean_sharpe")
        validation_ready = all(value is not None for value in (hit_rate, baseline_hit_rate, m_mae, n_mae, m_rmse, n_rmse, sharpe))

        diag_data = [
            diag_headers,
            [
                Paragraph("<b>Directional Hit Rate</b>", self.table_cell),
                Paragraph(f"<b>{hit_rate:.1f}%</b>" if hit_rate is not None else "N/A", self.table_cell_bold),
                Paragraph(f"{baseline_hit_rate:.1f}%" if baseline_hit_rate is not None else "N/A", self.table_cell),
                Paragraph(
                    f"{hit_rate - baseline_hit_rate:+.1f}%" if hit_rate is not None and baseline_hit_rate is not None else "N/A",
                    self.table_cell,
                ),
            ],
            [
                Paragraph("<b>Return Mean Absolute Error (MAE)</b>", self.table_cell),
                Paragraph(f"{m_mae:.5f}" if m_mae is not None else "N/A", self.table_cell),
                Paragraph(f"{n_mae:.5f}" if n_mae is not None else "N/A", self.table_cell),
                Paragraph(
                    f"{((n_mae - m_mae) / n_mae) * 100:+.1f}% error" if m_mae is not None and n_mae not in (None, 0) else "N/A",
                    self.table_cell,
                ),
            ],
            [
                Paragraph("<b>Return Root Mean Square Error (RMSE)</b>", self.table_cell),
                Paragraph(f"{m_rmse:.5f}" if m_rmse is not None else "N/A", self.table_cell),
                Paragraph(f"{n_rmse:.5f}" if n_rmse is not None else "N/A", self.table_cell),
                Paragraph(
                    f"{((n_rmse - m_rmse) / n_rmse) * 100:+.1f}% error" if m_rmse is not None and n_rmse not in (None, 0) else "N/A",
                    self.table_cell,
                ),
            ],
            [
                Paragraph("<b>Strategy Sharpe (per bar)</b>", self.table_cell),
                Paragraph(f"<b>{sharpe:.2f}</b>" if sharpe is not None else "N/A", self.table_cell_bold),
                Paragraph("N/A", self.table_cell),
                Paragraph("N/A", self.table_cell),
            ],
            [
                Paragraph("<b>Information Coefficient (IC)</b>", self.table_cell),
                Paragraph(f"<b>{overall_metrics['mean_ic']:.3f}</b>" if overall_metrics.get("mean_ic") is not None else "N/A", self.table_cell_bold),
                Paragraph("N/A", self.table_cell),
                Paragraph("N/A", self.table_cell),
            ],
            [
                Paragraph("<b>Lookback & Interval Resolution</b>", self.table_cell),
                Paragraph("10 calendar days; ticker-specific bar counts are in predictions.csv", self.table_cell),
                Paragraph("N/A", self.table_cell),
                Paragraph(
                    f"{overall_metrics.get('validated_tickers', 0)} ticker(s) validated" if validation_ready else "Insufficient data for at least one aggregate metric",
                    self.table_cell,
                ),
            ],
        ]

        diag_table = Table(diag_data, colWidths=[180, 120, 120, 120])
        diag_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("PADDING", (0, 0), (-1, -1), 5),
            ])
        )
        elements.append(diag_table)
        elements.append(Spacer(1, 14))

        # Feature Importance Chart
        if feature_importance_path and Path(feature_importance_path).exists():
            elements.append(Paragraph("Average model feature importance across validation folds (descriptive, not causal):", self.section_h1))
            elements.append(Image(str(feature_importance_path), width=6.2 * inch, height=2.6 * inch))

        elements.append(Spacer(1, 10))
        evaluator_note = (
            "<b>Source configuration:</b> Public source URLs and Apify Actor IDs are listed in "
            "<code>config/tickers.yaml</code>. Missing sources and insufficient histories are reported without synthetic replacements."
        )
        elements.append(Paragraph(evaluator_note, self.body_style))

        doc.build(elements)
        logger.info(f"Generated PDF research report successfully: {self.output_pdf_path}")
        return self.output_pdf_path
