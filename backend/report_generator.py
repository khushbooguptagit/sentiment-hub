"""Executive PDF report generator for Sentiment Analyzer using ReportLab.

Generates a clean, vector-sharp downloadable PDF report containing:
- Branded Sentiment Analyzer header & timestamp
- Summary KPI table (total, positive/neutral/negative %, avg confidence, offensive)
- Vector Sentiment Distribution Pie Chart
- Vector Emotion Distribution Horizontal Bar Chart
- Individual analyzed text records table
"""

from __future__ import annotations

import io
import os
from collections import Counter
from datetime import datetime
from typing import Any

from reportlab.graphics.charts.barcharts import HorizontalBarChart
from reportlab.graphics.charts.piecharts import Pie
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

MAX_PDF_REPORT_ROWS = int(os.getenv("MAX_PDF_REPORT_ROWS") or "250")

BRAND_INDIGO = colors.HexColor("#0F2C4C")
BRAND_DARK = colors.HexColor("#0B1F3A")
TEXT_MUTED = colors.HexColor("#5B728E")
SURFACE_LIGHT = colors.HexColor("#F4F7FA")
BORDER_COLOR = colors.HexColor("#DFE7F0")
POS_COLOR = colors.HexColor("#0D9488")
NEU_COLOR = colors.HexColor("#2D7BB6")
NEG_COLOR = colors.HexColor("#EF4444")
PURPLE_COLOR = colors.HexColor("#0F766E")

_FONT_INITIALIZED = False
_BODY_FONT = "Helvetica"
_BOLD_FONT = "Helvetica-Bold"


def _init_unicode_fonts() -> tuple[str, str]:
    """Try registering Windows Nirmala/Segoe UI TTF for crisp Hindi Devanagari support."""
    global _FONT_INITIALIZED, _BODY_FONT, _BOLD_FONT
    if _FONT_INITIALIZED:
        return _BODY_FONT, _BOLD_FONT
    _FONT_INITIALIZED = True

    candidates = [
        (r"C:\Windows\Fonts\Nirmala.ttc", 0, 1),
        (r"C:\Windows\Fonts\segoeui.ttf", None, None),
    ]
    for path, sub_reg, sub_bold in candidates:
        if not os.path.exists(path):
            continue
        try:
            if sub_reg is not None:
                pdfmetrics.registerFont(TTFont("NirmalaUI", path, subfontIndex=sub_reg))
                pdfmetrics.registerFont(TTFont("NirmalaUI-Bold", path, subfontIndex=sub_bold))
                _BODY_FONT, _BOLD_FONT = "NirmalaUI", "NirmalaUI-Bold"
                return _BODY_FONT, _BOLD_FONT
            else:
                pdfmetrics.registerFont(TTFont("SegoeUI", path))
                bold_path = r"C:\Windows\Fonts\segoeuib.ttf"
                if os.path.exists(bold_path):
                    pdfmetrics.registerFont(TTFont("SegoeUI-Bold", bold_path))
                    _BODY_FONT, _BOLD_FONT = "SegoeUI", "SegoeUI-Bold"
                else:
                    _BODY_FONT, _BOLD_FONT = "SegoeUI", "SegoeUI"
                return _BODY_FONT, _BOLD_FONT
        except Exception:
            continue
    return _BODY_FONT, _BOLD_FONT


def _escape_xml(text: str) -> str:
    return (
        str(text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _make_sentiment_pie(sent_counts: dict[str, int], font_name: str) -> Drawing:
    drawing = Drawing(250, 165)
    total = sum(sent_counts.values())
    title = String(125, 148, "Sentiment Distribution", textAnchor="middle", fontName=font_name, fontSize=11, fillColor=BRAND_DARK)
    drawing.add(title)
    if total == 0:
        drawing.add(String(125, 80, "No data", textAnchor="middle", fontSize=10, fillColor=TEXT_MUTED))
        return drawing

    data = [sent_counts.get("positive", 0), sent_counts.get("neutral", 0), sent_counts.get("negative", 0)]
    labels = [
        f"Pos ({data[0]})",
        f"Neu ({data[1]})",
        f"Neg ({data[2]})",
    ]
    pie = Pie()
    pie.x = 70
    pie.y = 22
    pie.width = 110
    pie.height = 110
    pie.data = data
    pie.labels = labels
    pie.sideLabels = True
    pie.slices.strokeWidth = 1
    pie.slices.strokeColor = colors.white
    pie.slices[0].fillColor = POS_COLOR
    pie.slices[1].fillColor = NEU_COLOR
    pie.slices[2].fillColor = NEG_COLOR
    for i in range(3):
        pie.slices[i].labelRadius = 1.25
        pie.slices[i].fontSize = 8
        pie.slices[i].fontName = font_name
    drawing.add(pie)
    return drawing


def _make_emotion_bar(emo_counts: dict[str, int], font_name: str) -> Drawing:
    drawing = Drawing(250, 165)
    title = String(125, 148, "Emotion Distribution", textAnchor="middle", fontName=font_name, fontSize=11, fillColor=BRAND_DARK)
    drawing.add(title)
    if not emo_counts:
        drawing.add(String(125, 80, "No emotion data", textAnchor="middle", fontSize=10, fillColor=TEXT_MUTED))
        return drawing

    ordered = sorted(emo_counts.items(), key=lambda kv: kv[1])[-6:]
    labels = [k.title() for k, _ in ordered]
    values = [int(v) for _, v in ordered]

    bc = HorizontalBarChart()
    bc.x = 72
    bc.y = 22
    bc.height = 112
    bc.width = 158
    bc.data = [values]
    bc.categoryAxis.categoryNames = labels
    bc.categoryAxis.labels.fontSize = 8
    bc.categoryAxis.labels.fontName = font_name
    bc.valueAxis.valueMin = 0
    bc.valueAxis.valueMax = max(values) + 1
    bc.valueAxis.valueStep = max(1, (max(values) + 1) // 4)
    bc.valueAxis.labels.fontSize = 7
    bc.bars[0].fillColor = PURPLE_COLOR
    bc.bars[0].strokeColor = colors.white
    bc.barLabelFormat = "%d"
    bc.barLabels.fontSize = 7
    bc.barLabels.nudge = 6
    drawing.add(bc)
    return drawing


def generate_sentiment_pdf(
    items: list[dict[str, Any]],
    report_title: str = "Sentiment Analyzer — Analysis Report",
    source_label: str = "Sentiment Analyzer Workspace",
) -> bytes:
    """Build a complete PDF report bytes payload from analyzed records."""
    body_font, bold_font = _init_unicode_fonts()
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "SentTitle",
        parent=styles["Heading1"],
        fontName=bold_font,
        fontSize=19,
        textColor=colors.white,
        leading=23,
        spaceAfter=2,
    )
    sub_style = ParagraphStyle(
        "SentSub",
        parent=styles["Normal"],
        fontName=body_font,
        fontSize=9.5,
        textColor=colors.HexColor("#CBE8F6"),
        leading=13,
    )
    h2_style = ParagraphStyle(
        "SentH2",
        parent=styles["Heading2"],
        fontName=bold_font,
        fontSize=12,
        textColor=BRAND_DARK,
        spaceBefore=12,
        spaceAfter=6,
    )
    cell_style = ParagraphStyle(
        "SentCell",
        parent=styles["Normal"],
        fontName=body_font,
        fontSize=7.8,
        leading=10.2,
        textColor=BRAND_DARK,
    )
    note_style = ParagraphStyle(
        "SentNote",
        parent=styles["Normal"],
        fontName=body_font,
        fontSize=8,
        textColor=TEXT_MUTED,
        spaceBefore=6,
    )

    clean_items = [it for it in (items or []) if isinstance(it, dict)][:MAX_PDF_REPORT_ROWS]
    total = len(clean_items)
    sent_counter: Counter[str] = Counter()
    emo_counter: Counter[str] = Counter()
    lang_counter: Counter[str] = Counter()
    off_count = 0
    conf_sum = 0.0

    for it in clean_items:
        s = str(it.get("sentiment") or "neutral").lower()
        sent_counter[s] += 1
        em = str(it.get("emotion") or "").lower()
        if em:
            emo_counter[em] += 1
        lg = str(it.get("language") or "english").lower()
        lang_counter[lg] += 1
        if it.get("is_offensive") or str(it.get("offensive_status") or "").lower() == "offensive":
            off_count += 1
        conf_sum += float(it.get("confidence") or 0.0)

    pos_n = int(sent_counter["positive"])
    neu_n = int(sent_counter["neutral"])
    neg_n = int(sent_counter["negative"])
    pos_pct = (pos_n / total * 100) if total else 0.0
    neu_pct = (neu_n / total * 100) if total else 0.0
    neg_pct = (neg_n / total * 100) if total else 0.0
    avg_conf = (conf_sum / total * 100) if total else 0.0
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=1.5 * cm,
        rightMargin=1.5 * cm,
        topMargin=1.4 * cm,
        bottomMargin=1.5 * cm,
        title=report_title,
        author="Sentiment Analyzer",
    )

    story: list[Any] = []

    # 1. Branded Header Banner
    banner_tbl = Table(
        [
            [
                Paragraph(_escape_xml(report_title), title_style),
            ],
            [
                Paragraph(
                    f"Source: {_escape_xml(source_label)} &nbsp;|&nbsp; Generated: {now_str} &nbsp;|&nbsp; Total Records: {total}",
                    sub_style,
                ),
            ],
        ],
        colWidths=[18.0 * cm],
    )
    banner_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), BRAND_INDIGO),
                ("LEFTPADDING", (0, 0), (-1, -1), 16),
                ("RIGHTPADDING", (0, 0), (-1, -1), 16),
                ("TOPPADDING", (0, 0), (0, 0), 14),
                ("BOTTOMPADDING", (0, 0), (0, 0), 2),
                ("BOTTOMPADDING", (0, 1), (0, 1), 13),
                ("ROUNDEDCORNERS", [8, 8, 8, 8]),
            ]
        )
    )
    story.append(banner_tbl)
    story.append(Spacer(1, 12))

    # 2. Summary KPI Grid
    story.append(Paragraph("Executive Summary", h2_style))
    kpi_data = [
        ["TOTAL ANALYSES", "POSITIVE", "NEUTRAL", "NEGATIVE", "AVG CONF.", "OFFENSIVE"],
        [
            str(total),
            f"{pos_pct:.1f}% ({pos_n})",
            f"{neu_pct:.1f}% ({neu_n})",
            f"{neg_pct:.1f}% ({neg_n})",
            f"{avg_conf:.1f}%",
            str(off_count),
        ],
    ]
    kpi_tbl = Table(kpi_data, colWidths=[3.0 * cm] * 6)
    kpi_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), SURFACE_LIGHT),
                ("TEXTCOLOR", (0, 0), (-1, 0), TEXT_MUTED),
                ("FONTNAME", (0, 0), (-1, 0), bold_font),
                ("FONTSIZE", (0, 0), (-1, 0), 7.2),
                ("FONTNAME", (0, 1), (-1, 1), bold_font),
                ("FONTSIZE", (0, 1), (-1, 1), 10.5),
                ("TEXTCOLOR", (1, 1), (1, 1), POS_COLOR),
                ("TEXTCOLOR", (2, 1), (2, 1), NEU_COLOR),
                ("TEXTCOLOR", (3, 1), (3, 1), NEG_COLOR),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.6, BORDER_COLOR),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(kpi_tbl)
    story.append(Spacer(1, 12))

    # 3. Side-by-side Vector Charts
    story.append(Paragraph("Distribution Charts", h2_style))
    pie_drawing = _make_sentiment_pie(
        {"positive": pos_n, "neutral": neu_n, "negative": neg_n}, body_font
    )
    emo_drawing = _make_emotion_bar(dict(emo_counter), body_font)
    charts_tbl = Table([[pie_drawing, emo_drawing]], colWidths=[9.0 * cm, 9.0 * cm])
    charts_tbl.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (0, 0), 0.6, BORDER_COLOR),
                ("BOX", (1, 0), (1, 0), 0.6, BORDER_COLOR),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(charts_tbl)
    story.append(Spacer(1, 12))

    # 4. Individual Analysis Results Table
    story.append(Paragraph("Individual Analysis Results", h2_style))
    if not clean_items:
        story.append(Paragraph("No analysis records provided.", note_style))
    else:
        rows: list[list[Any]] = [["#", "Text Excerpt", "Lang", "Sentiment", "Conf.", "Emotion"]]
        sent_row_styles: list[tuple] = []
        for idx, it in enumerate(clean_items, start=1):
            raw_txt = str(it.get("text") or "").strip()
            if len(raw_txt) > 130:
                raw_txt = raw_txt[:130] + "..."
            sent_key = str(it.get("sentiment") or "neutral").lower()
            sent_lbl = sent_key.title()
            conf_pct = f"{float(it.get('confidence') or 0.0) * 100:.1f}%"
            lang_lbl = str(it.get("language") or "en")[:4].upper()
            emo_lbl = str(it.get("emotion_label") or it.get("emotion") or "—").title()
            rows.append([str(idx), Paragraph(_escape_xml(raw_txt), cell_style), lang_lbl, sent_lbl, conf_pct, emo_lbl])
            if sent_key == "positive":
                sent_row_styles.append(("TEXTCOLOR", (3, idx), (3, idx), POS_COLOR))
            elif sent_key == "negative":
                sent_row_styles.append(("TEXTCOLOR", (3, idx), (3, idx), NEG_COLOR))
            else:
                sent_row_styles.append(("TEXTCOLOR", (3, idx), (3, idx), NEU_COLOR))

        detail_tbl = Table(
            rows,
            colWidths=[0.9 * cm, 9.2 * cm, 1.5 * cm, 2.2 * cm, 1.8 * cm, 2.4 * cm],
            repeatRows=1,
        )
        base_style = [
            ("BACKGROUND", (0, 0), (-1, 0), BRAND_DARK),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), bold_font),
            ("FONTSIZE", (0, 0), (-1, 0), 8),
            ("FONTNAME", (0, 1), (-1, -1), body_font),
            ("FONTSIZE", (0, 1), (-1, -1), 7.8),
            ("FONTNAME", (3, 1), (3, -1), bold_font),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SURFACE_LIGHT]),
            ("GRID", (0, 0), (-1, -1), 0.4, BORDER_COLOR),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ALIGN", (0, 0), (0, -1), "CENTER"),
            ("ALIGN", (2, 0), (5, -1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]
        detail_tbl.setStyle(TableStyle(base_style + sent_row_styles))
        story.append(detail_tbl)

    if len(items or []) > MAX_PDF_REPORT_ROWS:
        story.append(
            Paragraph(
                f"Note: Showing first {MAX_PDF_REPORT_ROWS} of {len(items)} records.",
                note_style,
            )
        )

    story.append(
        Paragraph(
            "Generated by Sentiment Analyzer (scikit-learn + faster-whisper). All metrics reflect real model predictions.",
            note_style,
        )
    )
    doc.build(story)
    return buf.getvalue()
