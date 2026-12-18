"""Enterprise SaaS Navy & Slate UI theme, HTML visual blocks, and Plotly theme.

Adapted from the reference UI design without external CDN font imports.
"""

from __future__ import annotations

import html

import plotly.graph_objects as go
import streamlit as st

NAVY_950 = "#071120"
NAVY_900 = "#0B192E"
NAVY_800 = "#13294B"
NAVY_700 = "#1E3A66"
BLUE_600 = "#2563EB"
BLUE_500 = "#3B82F6"
TEAL_600 = "#0D9488"
AMBER_600 = "#D97706"
RED_600 = "#DC2626"
SLATE_900 = "#0F172A"
SLATE_700 = "#334155"
SLATE_500 = "#64748B"
SLATE_200 = "#E2E8F0"
BG_LIGHT = "#F8FAFC"


def inject_theme_css() -> None:
    """Inject refined SaaS CSS using system fonts (zero external CDN requests)."""
    st.markdown(
        """
        <style>
        html, body, [class*="css"] {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            color: #0F172A;
        }
        .stApp {
            background-color: #F8FAFC;
        }
        .block-container,
        div[data-testid="stMainBlockContainer"] {
            padding-top: 1.3rem;
            padding-bottom: 2.2rem;
            padding-left: 1.5rem;
            padding-right: 1.5rem;
            max-width: 100%;
        }

        /* Native bordered containers styled like SaaS cards */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0 !important;
            border-radius: 12px !important;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        }

        /* Deep Navy Sidebar */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #071120 0%, #0D1E3A 100%);
            border-right: 1px solid #1B3358;
        }
        section[data-testid="stSidebar"] * {
            color: #CBD5E1;
        }
        section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            border-color: #475569 !important;
            color: #0F172A !important;
        }
        section[data-testid="stSidebar"] div[data-baseweb="select"] * {
            color: #0F172A !important;
        }
        section[data-testid="stSidebar"] div[data-baseweb="select"] svg,
        section[data-testid="stSidebar"] div[data-baseweb="select"] svg path {
            fill: #0F172A !important;
            color: #0F172A !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stLinkButton"] a,
        section[data-testid="stSidebar"] a[data-testid="stBaseLinkButton-secondary"] {
            background: #2563EB !important;
            border: 1px solid #3B82F6 !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            border-radius: 8px !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stLinkButton"] a *,
        section[data-testid="stSidebar"] a[data-testid="stBaseLinkButton-secondary"] * {
            color: #FFFFFF !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stLinkButton"] a:hover,
        section[data-testid="stSidebar"] a[data-testid="stBaseLinkButton-secondary"]:hover {
            background: #1D4ED8 !important;
            color: #FFFFFF !important;
        }
        div[data-baseweb="popover"] ul[role="listbox"],
        div[data-baseweb="popover"] ul[role="listbox"] li {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
        }
        div[data-baseweb="popover"] ul[role="listbox"] li:hover {
            background-color: #EFF6FF !important;
            color: #0B192E !important;
        }
        section[data-testid="stSidebar"] .stRadio > label {
            display: none;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 0.18rem;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            background: transparent;
            border-radius: 8px;
            padding: 0.45rem 0.75rem;
            border: 1px solid transparent;
            transition: background 0.15s ease, color 0.15s ease;
            cursor: pointer;
            font-size: 0.88rem;
            font-weight: 500;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
            display: none;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background: rgba(255, 255, 255, 0.07);
            color: #FFFFFF;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
            background: #2563EB;
            border-color: #3B82F6;
            color: #FFFFFF !important;
            font-weight: 600;
            box-shadow: 0 2px 8px rgba(37, 99, 235, 0.32);
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) * {
            color: #FFFFFF !important;
        }

        .sidebar-brand {
            padding: 0.15rem 0 0.75rem 0;
            border-bottom: 1px solid rgba(148, 163, 184, 0.16);
            margin-bottom: 0.65rem;
        }
        .sidebar-kicker {
            font-size: 0.66rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #93C5FD !important;
            font-weight: 700;
            margin-bottom: 0.18rem;
        }
        .sidebar-title {
            font-size: 1.15rem;
            font-weight: 800;
            color: #FFFFFF !important;
            line-height: 1.2;
        }
        .sidebar-tag {
            font-size: 0.74rem;
            color: #94A3B8 !important;
            margin-top: 0.15rem;
        }
        .sidebar-footer {
            margin-top: 0.85rem;
            padding: 0.65rem 0.75rem;
            border-radius: 10px;
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(148, 163, 184, 0.15);
            font-size: 0.74rem;
            line-height: 1.45;
            color: #94A3B8 !important;
        }

        /* Hero Banner */
        .hero-banner {
            background: radial-gradient(circle at 88% 18%, rgba(37, 99, 235, 0.28), transparent 45%),
                        linear-gradient(125deg, #071120 0%, #0E2344 65%, #163362 100%);
            color: #FFFFFF;
            border-radius: 14px;
            padding: 1.4rem 1.7rem;
            margin-bottom: 0.85rem;
            border: 1px solid #1E3A66;
            box-shadow: 0 8px 24px rgba(7, 17, 32, 0.12);
        }
        .hero-kicker {
            display: inline-block;
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #93C5FD;
            background: rgba(37, 99, 235, 0.22);
            border: 1px solid rgba(147, 197, 253, 0.3);
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            margin-bottom: 0.45rem;
        }
        .hero-title {
            font-size: 1.65rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #FFFFFF;
            margin: 0 0 0.3rem 0;
            line-height: 1.18;
        }
        .hero-subtitle {
            font-size: 0.92rem;
            color: #CBD5E1;
            margin: 0;
            line-height: 1.45;
            max-width: 820px;
        }

        /* Page Header */
        .page-header {
            margin-bottom: 0.85rem;
            padding-bottom: 0.6rem;
            border-bottom: 1px solid #E2E8F0;
        }
        .page-header-kicker {
            font-size: 0.68rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: #2563EB;
            margin-bottom: 0.1rem;
        }
        .page-header-title {
            font-size: 1.35rem;
            font-weight: 800;
            color: #0B192E;
            margin: 0;
            line-height: 1.2;
        }
        .page-header-desc {
            font-size: 0.84rem;
            color: #64748B;
            margin-top: 0.18rem;
            line-height: 1.35;
        }

        /* KPI Cards */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
            height: 100%;
        }
        .kpi-top {
            display: flex;
            align-items: center;
            gap: 0.42rem;
            margin-bottom: 0.25rem;
        }
        .kpi-dot {
            width: 7px;
            height: 7px;
            border-radius: 999px;
            display: inline-block;
            flex-shrink: 0;
        }
        .dot-navy { background: #0B192E; }
        .dot-blue { background: #2563EB; }
        .dot-teal { background: #0D9488; }
        .dot-amber { background: #D97706; }
        .dot-red { background: #DC2626; }
        .kpi-label {
            font-size: 0.71rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.055em;
            color: #64748B;
        }
        .kpi-value {
            font-size: 1.45rem;
            font-weight: 800;
            color: #0B192E;
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
            margin-bottom: 0.18rem;
        }
        .kpi-delta {
            font-size: 0.75rem;
            color: #64748B;
            line-height: 1.3;
        }

        .sec-title {
            font-size: 0.92rem;
            font-weight: 700;
            color: #0B192E;
            margin-bottom: 0.45rem;
        }

        /* Status Pills */
        .pill {
            display: inline-block;
            padding: 0.14rem 0.52rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            line-height: 1.35;
        }
        .pill-red { background: #FEE2E2; color: #991B1B; }
        .pill-amber { background: #FEF3C7; color: #92400E; }
        .pill-blue { background: #DBEAFE; color: #1E40AF; }
        .pill-teal { background: #CCFBF1; color: #115E59; }
        .pill-slate { background: #F1F5F9; color: #334155; }

        /* Visual Problem Gap Block */
        .gap-grid {
            display: grid;
            grid-template-columns: 1fr auto 1fr;
            gap: 0.65rem;
            align-items: stretch;
        }
        .gap-box {
            border-radius: 10px;
            padding: 0.85rem 0.95rem;
            border: 1px solid #E2E8F0;
            background: #F8FAFC;
        }
        .gap-box.system { border-left: 3px solid #2563EB; background: #F8FAFF; }
        .gap-box.physical { border-left: 3px solid #DC2626; background: #FFF9F9; }
        .gap-tag {
            font-size: 0.68rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748B;
            margin-bottom: 0.22rem;
        }
        .gap-num { font-size: 1.12rem; font-weight: 800; margin-bottom: 0.22rem; }
        .gap-desc { font-size: 0.78rem; color: #475569; line-height: 1.36; }
        .gap-vs {
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.72rem;
            font-weight: 800;
            color: #64748B;
        }

        /* 5-Step Pipeline */
        .pipe-wrap {
            display: flex;
            align-items: stretch;
            gap: 0.4rem;
            flex-wrap: wrap;
            padding-top: 0.2rem;
        }
        .pipe-node {
            flex: 1 1 120px;
            min-width: 120px;
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.7rem 0.8rem;
        }
        .pipe-step {
            font-size: 0.66rem;
            font-weight: 800;
            color: #2563EB;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            margin-bottom: 0.18rem;
        }
        .pipe-title { font-size: 0.84rem; font-weight: 700; color: #0B192E; margin-bottom: 0.16rem; }
        .pipe-sub { font-size: 0.74rem; color: #64748B; line-height: 1.32; }
        .pipe-arrow {
            display: flex;
            align-items: center;
            color: #94A3B8;
            font-size: 1rem;
            font-weight: 700;
            flex-shrink: 0;
        }

        .notice-bar {
            background: #F1F5F9;
            border: 1px solid #E2E8F0;
            border-left: 3px solid #2563EB;
            border-radius: 8px;
            padding: 0.5rem 0.85rem;
            font-size: 0.79rem;
            color: #334155;
            margin-bottom: 0.75rem;
        }
        .notice-warn {
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 3px solid #D97706;
            border-radius: 8px;
            padding: 0.5rem 0.85rem;
            font-size: 0.79rem;
            color: #78350F;
            margin-bottom: 0.75rem;
        }

        div.stButton > button[kind="primary"] {
            background: #2563EB;
            border: 1px solid #1D4ED8;
            color: #FFFFFF;
            font-weight: 600;
            border-radius: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(kicker: str, title: str, description: str) -> None:
    """Render a minimal, clean SaaS page header."""
    st.markdown(
        f"""
        <div class="page-header">
            <div class="page-header-kicker">{html.escape(kicker)}</div>
            <h1 class="page-header-title">{html.escape(title)}</h1>
            <div class="page-header-desc">{html.escape(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str = "", accent: str = "navy") -> None:
    """Render a crisp SaaS KPI card with semantic status dot."""
    dot_cls = (
        f"dot-{accent}" if accent in {"navy", "blue", "teal", "amber", "red"} else "dot-navy"
    )
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-dot {dot_cls}"></span>
                <span class="kpi-label">{html.escape(label)}</span>
            </div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-delta">{html.escape(delta)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_theme(
    fig: go.Figure,
    height: int = 350,
    title: str | None = None,
    subtitle: str | None = None,
) -> go.Figure:
    """Apply clean commercial SaaS Plotly styling with zero overlapping headers."""
    full_title = ""
    if title and subtitle:
        full_title = (
            f"<b>{title}</b><br>"
            f"<span style='font-size:11px;font-weight:400;color:#64748B;'>{subtitle}</span>"
        )
    elif title:
        full_title = f"<b>{title}</b>"

    layout_kwargs: dict = {
        "template": "plotly_white",
        "height": height,
        "margin": dict(l=14, r=18, t=78 if subtitle else (56 if title else 24), b=24),
        "paper_bgcolor": "#FFFFFF",
        "plot_bgcolor": "#FFFFFF",
        "font": dict(family="-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif", size=11.5, color="#334155"),
        "hoverlabel": dict(
            bgcolor="#0B192E",
            bordercolor="#1E3A66",
            font=dict(size=12, color="#FFFFFF"),
        ),
        "legend": dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(255,255,255,0.92)",
            font=dict(size=11, color="#475569"),
        ),
        "hovermode": "x unified",
    }
    if full_title:
        layout_kwargs["title"] = dict(
            text=full_title,
            font=dict(size=13.5, color="#0B192E"),
            x=0.0,
            xanchor="left",
            y=0.96,
            yanchor="top",
        )
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        automargin=True,
        showgrid=False,
        showline=True,
        linecolor="#E2E8F0",
        tickfont=dict(size=10.5, color="#64748B"),
        title_font=dict(size=11, color="#475569"),
    )
    fig.update_yaxes(
        automargin=True,
        showgrid=True,
        gridcolor="#F1F5F9",
        gridwidth=1,
        zeroline=False,
        showline=False,
        tickfont=dict(size=10.5, color="#64748B"),
        title_font=dict(size=11, color="#475569"),
    )
    return fig
