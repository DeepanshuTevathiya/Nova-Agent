from datetime import datetime
import html
import json
import re
import time
from urllib.parse import urlparse

from groq import RateLimitError
import streamlit as st

from agent import critic_chain, get_reader_agent, get_search_agent, writer_chain


# ---------------------------------------------------------------------------
# Constants & Theme Tokens
# ---------------------------------------------------------------------------

PIPELINE_STEPS = [
    ("Search", "Scanning live web sources..."),
    ("Read", "Reading the strongest source in depth..."),
    ("Draft", "Synthesizing findings into a draft..."),
    ("Critique", "Reviewing claims, clarity, and gaps..."),
    ("Finalize", "Polishing the final report..."),
]

STARTER_TOPICS = [
    "Impact of quantum computing on cryptography",
    "Solid-state EV batteries breakthroughs 2026",
    "AI agents in clinical trials & drug discovery",
    "Commercial fusion energy milestones",
]

LIGHT_TOKENS = """
    color-scheme: light;
    --bg-gradient: linear-gradient(180deg, #FFF9F2 0%, #FFF2E8 45%, #FFFFFF 100%);
    --blob-opacity: 0.40;
    --surface: rgba(255, 255, 255, 0.78);
    --surface-solid: #FFFFFF;
    --surface-soft: rgba(255, 245, 238, 0.85);
    --surface-hover: rgba(255, 255, 255, 0.96);
    --text: #16161F;
    --text-soft: #26263A;
    --muted: #6A6A7A;
    --border: rgba(22, 22, 31, 0.08);
    --border-strong: rgba(255, 61, 129, 0.34);
    --shadow: 0 12px 32px rgba(22, 22, 31, 0.06);
    --shadow-lg: 0 20px 50px rgba(124, 92, 255, 0.12);
    --accent-1: #FF3D81;
    --accent-2: #7C5CFF;
    --accent-3: #00C2CB;
    --pill-bg: linear-gradient(90deg, rgba(255, 61, 129, 0.12), rgba(124, 92, 255, 0.12));
    --pill-text: #7C2AA0;
    --success-bg: rgba(16, 185, 129, 0.12);
    --success-text: #047857;
    --error-bg: rgba(239, 68, 68, 0.10);
    --error-text: #B91C1C;
    --code-bg: rgba(22, 22, 31, 0.05);
"""

DARK_TOKENS = """
    color-scheme: dark;
    --bg-gradient: linear-gradient(180deg, #17151D 0%, #211A27 42%, #111217 100%);
    --blob-opacity: 0.44;
    --surface: rgba(32, 27, 42, 0.74);
    --surface-solid: #24212B;
    --surface-soft: rgba(42, 35, 49, 0.78);
    --surface-hover: rgba(50, 41, 60, 0.94);
    --text: #F8F5FC;
    --text-soft: #EEE8F4;
    --muted: #B9B0C5;
    --border: rgba(255, 255, 255, 0.13);
    --border-strong: rgba(255, 95, 162, 0.42);
    --shadow: 0 14px 36px rgba(0, 0, 0, 0.34);
    --shadow-lg: 0 24px 60px rgba(0, 0, 0, 0.45);
    --accent-1: #FF5FA2;
    --accent-2: #7C5CFF;
    --accent-3: #00D6C6;
    --pill-bg: linear-gradient(90deg, rgba(255, 95, 162, 0.18), rgba(124, 92, 255, 0.22));
    --pill-text: #F4C4DE;
    --success-bg: rgba(16, 185, 129, 0.16);
    --success-text: #6EE7B7;
    --error-bg: rgba(239, 68, 68, 0.16);
    --error-text: #FCA5A5;
    --code-bg: rgba(255, 255, 255, 0.08);
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def to_text(obj) -> str:
    """Normalize LangChain outputs (AIMessage / str / dict) into plain text."""
    if obj is None:
        return ""
    if isinstance(obj, str):
        return obj
    if hasattr(obj, "content"):
        return obj.content
    if isinstance(obj, dict) and "content" in obj:
        return obj["content"]
    return str(obj)


def safe_filename(topic: str) -> str:
    """Sanitize a research topic into a cross-platform .md filename."""
    cleaned = re.sub(r'[\\/:*?"<>|]+', "", topic).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)[:48].strip("_")
    return f"{cleaned or 'nova'}_report.md"


def extract_critic_score(critique_text: str) -> str | None:
    """Extract 'X/10' score from critic output if present."""
    match = re.search(r"Score\s*:\s*(\d+(?:\.\d+)?\s*/\s*10)", critique_text, re.IGNORECASE)
    return match.group(1).replace(" ", "") if match else None


def compute_report_stats(report_text: str) -> dict:
    """Compute word count, reading time, and unique URL count for a report."""
    words = len(re.findall(r"\b\w+\b", report_text))
    read_mins = max(1, round(words / 200)) if words else 0
    urls = set(re.findall(r"https?://[^\s\)\]>\"']+", report_text))
    return {"words": words, "read_mins": read_mins, "url_count": len(urls)}


def parse_search_sources(raw_text: str) -> list[dict]:
    """Parse search agent output into structured source cards."""
    if not raw_text.strip():
        return []

    sources = []
    blocks = re.split(r"(?:^|\n)-{3,}(?:\n|$)|(?=\n?Title\s*:)", raw_text.strip())
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        title_m = re.search(r"Title\s*:\s*(.+)", block, re.IGNORECASE)
        url_m = re.search(r"URL\s*:\s*(https?://\S+)", block, re.IGNORECASE)
        content_m = re.search(r"Content\s*:\s*(.+)", block, re.IGNORECASE | re.DOTALL)
        if title_m or url_m:
            url = url_m.group(1).rstrip(".,;)") if url_m else ""
            domain = urlparse(url).netloc.replace("www.", "") if url else ""
            title = title_m.group(1).strip() if title_m else (domain or "Web Source")
            snippet = content_m.group(1).strip() if content_m else ""
            sources.append({"title": title, "url": url, "domain": domain, "snippet": snippet})

    if not sources:
        urls = list(dict.fromkeys(re.findall(r"https?://[^\s\)\]>\"']+", raw_text)))
        for url in urls:
            domain = urlparse(url).netloc.replace("www.", "")
            sources.append({"title": domain or "Source", "url": url, "domain": domain, "snippet": ""})

    return sources


def build_theme_css(theme_mode: str) -> str:
    """Build CSS supporting Auto (OS), Light, and Dark modes with Sleek Editorial Glass."""
    if theme_mode == "Dark":
        token_css = f":root {{\n{DARK_TOKENS}\n}}"
    elif theme_mode == "Light":
        token_css = f":root {{\n{LIGHT_TOKENS}\n}}"
    else:
        token_css = f":root {{\n{LIGHT_TOKENS}\n}}\n@media (prefers-color-scheme: dark) {{\n:root {{\n{DARK_TOKENS}\n}}\n}}"

    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap');

{token_css}

html {{ scroll-behavior: smooth; }}
html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text);
}}
h1, h2, h3, h4, .brand, .hero-title {{
    font-family: 'Space Grotesk', sans-serif;
    color: var(--text);
}}

#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stToolbar"], [data-testid="stSidebar"] {{
    display: none !important;
}}
[data-testid="stHeader"] {{
    background: transparent !important;
    height: 0 !important;
    min-height: 0 !important;
}}

[data-testid="stAppViewContainer"] {{
    background: var(--bg-gradient) !important;
    color: var(--text) !important;
}}

.block-container {{
    position: relative;
    z-index: 1;
    max-width: 1060px !important;
    padding-top: 1.1rem !important;
    padding-bottom: 3rem !important;
}}

/* ---------- Moving Ambient Blobs ---------- */
.blob-bg {{
    position: fixed;
    inset: 0;
    pointer-events: none;
    overflow: hidden;
    z-index: 0;
}}
.blob {{
    position: absolute;
    border-radius: 58% 42% 65% 35% / 45% 55% 45% 55%;
    filter: blur(42px);
    opacity: var(--blob-opacity);
    animation: float 16s ease-in-out infinite;
    will-change: transform;
}}
.blob-a {{
    width: 380px; height: 380px; top: -110px; left: -90px;
    background: radial-gradient(circle at 30% 30%, #FF5FA2, #FF3D81);
    animation-delay: 0s;
}}
.blob-b {{
    width: 340px; height: 340px; top: -70px; right: -80px;
    background: radial-gradient(circle at 60% 40%, #7C5CFF, #4F2AD1);
    animation-delay: -4s;
}}
.blob-c {{
    width: 260px; height: 260px; top: 18%; left: 42%;
    background: radial-gradient(circle at 40% 40%, #FFC93C, #FF9F1C);
    animation-delay: -8s;
    opacity: calc(var(--blob-opacity) * 0.72);
}}
.blob-d {{
    width: 240px; height: 240px; bottom: 8%; right: 20%;
    background: radial-gradient(circle at 50% 50%, #00D6C6, #00A8AE);
    animation-delay: -2s;
    opacity: calc(var(--blob-opacity) * 0.68);
}}
@keyframes float {{
    0%   {{ transform: translate(0, 0) rotate(0deg) scale(1); }}
    33%  {{ transform: translate(26px, -28px) rotate(10deg) scale(1.07); }}
    66%  {{ transform: translate(-22px, 20px) rotate(-8deg) scale(0.96); }}
    100% {{ transform: translate(0, 0) rotate(0deg) scale(1); }}
}}

/* ---------- Navbar ---------- */
.st-key-navbar {{
    background: var(--surface);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 10px 18px;
    margin-bottom: 18px;
    box-shadow: var(--shadow);
}}
.brand-row {{
    display: flex; align-items: center; gap: 10px; min-height: 36px;
}}
.brand-mark {{
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700; font-size: 1.25rem; letter-spacing: -0.02em;
    color: var(--text);
}}
.brand-mark .grad-dot {{
    background: linear-gradient(135deg, var(--accent-1), var(--accent-2));
    -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;
}}
.brand-badge {{
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase;
    padding: 3px 10px; border-radius: 999px;
    background: var(--pill-bg); color: var(--pill-text);
    border: 1px solid var(--border);
}}

/* ---------- Segmented theme control & secondary buttons ---------- */
[data-testid="stSegmentedControl"] > div {{
    background: var(--surface-soft) !important;
    border: 1px solid var(--border) !important;
    border-radius: 999px !important;
    padding: 3px !important;
}}
[data-testid="stSegmentedControl"] button {{
    border-radius: 999px !important;
    color: var(--muted) !important;
    font-size: 0.80rem !important;
    font-weight: 600 !important;
    border: none !important;
    background: transparent !important;
}}
[data-testid="stSegmentedControl"] button[aria-checked="true"] {{
    background: var(--surface-solid) !important;
    color: var(--text) !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.10) !important;
}}

/* ---------- Hero ---------- */
.hero {{
    text-align: center;
    padding: 38px 12px 18px;
}}
.pill-tag {{
    display: inline-flex; align-items: center; gap: 6px;
    padding: 6px 14px; border-radius: 999px;
    background: var(--pill-bg); color: var(--pill-text);
    border: 1px solid var(--border);
    font-size: 0.80rem; font-weight: 600; letter-spacing: 0.02em;
    margin-bottom: 18px;
}}
.hero-title {{
    font-size: clamp(2.2rem, 4.5vw, 3.35rem);
    font-weight: 700; line-height: 1.08; letter-spacing: -0.03em;
    color: var(--text); margin: 0 auto 14px; max-width: 760px;
}}
.hero-title .grad {{
    background: linear-gradient(90deg, var(--accent-1), var(--accent-2) 45%, var(--accent-3) 75%, var(--accent-1));
    background-size: 200% auto;
    -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;
    animation: shine 6s linear infinite;
}}
@keyframes shine {{
    to {{ background-position: 200% center; }}
}}
.hero-sub {{
    font-size: 1.03rem; line-height: 1.6; color: var(--muted);
    max-width: 590px; margin: 0 auto 20px;
}}

/* ---------- Lively Marquee ---------- */
.marquee-wrap {{
    overflow: hidden;
    position: relative;
    padding: 8px 0 24px;
    -webkit-mask-image: linear-gradient(90deg, transparent, #000 10%, #000 90%, transparent);
    mask-image: linear-gradient(90deg, transparent, #000 10%, #000 90%, transparent);
}}
.marquee {{
    display: flex;
    width: max-content;
    gap: 12px;
    animation: scroll 22s linear infinite;
}}
.marquee:hover {{
    animation-play-state: paused;
}}
.marquee span {{
    white-space: nowrap;
    padding: 8px 18px;
    border-radius: 999px;
    font-weight: 600;
    font-size: 0.86rem;
    background: var(--surface);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid var(--border);
    color: var(--text-soft);
    box-shadow: var(--shadow);
}}
@keyframes scroll {{
    from {{ transform: translateX(0); }}
    to {{ transform: translateX(-50%); }}
}}

/* ---------- Search Shell ---------- */
.st-key-search_shell {{
    background: var(--surface);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid var(--border);
    border-radius: 22px;
    padding: 14px 16px;
    box-shadow: var(--shadow-lg);
    margin: 0 auto 12px;
}}
.st-key-search_shell [data-testid="stForm"] {{
    border: none !important; padding: 0 !important; background: transparent !important;
}}
div[data-testid="stTextInput"] input {{
    background: var(--surface-soft) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    padding: 13px 16px !important;
    font-size: 0.98rem !important;
    color: var(--text) !important;
    transition: border-color 0.18s ease, box-shadow 0.18s ease, background 0.18s ease;
}}
div[data-testid="stTextInput"] input::placeholder {{
    color: var(--muted) !important; opacity: 1 !important;
}}
div[data-testid="stTextInput"] input:focus {{
    background: var(--surface-solid) !important;
    border-color: var(--accent-1) !important;
    box-shadow: 0 0 0 3px var(--pill-bg) !important;
}}
div[data-testid="stTextInput"] label {{ display: none !important; }}

/* Primary Research Button (Submit & Primary) */
button[kind="primaryFormSubmit"],
button[kind="primary"] {{
    background: linear-gradient(135deg, var(--accent-1), var(--accent-2)) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 14px !important;
    padding: 0.72rem 1.1rem !important;
    font-weight: 600 !important;
    font-size: 0.96rem !important;
    box-shadow: 0 8px 22px rgba(99, 102, 241, 0.28) !important;
    transition: transform 0.15s ease, filter 0.15s ease !important;
}}
button[kind="primaryFormSubmit"]:hover,
button[kind="primary"]:hover {{
    transform: translateY(-1px);
    filter: brightness(1.06);
}}

/* Secondary / Chip / Download Buttons */
button[kind="secondary"],
button[kind="secondaryFormSubmit"],
[data-testid="stDownloadButton"] button {{
    background: var(--surface) !important;
    color: var(--text-soft) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    box-shadow: none !important;
    transition: border-color 0.16s ease, color 0.16s ease, background 0.16s ease !important;
}}
button[kind="secondary"]:hover,
button[kind="secondaryFormSubmit"]:hover,
[data-testid="stDownloadButton"] button:hover {{
    border-color: var(--border-strong) !important;
    background: var(--surface-hover) !important;
    color: var(--text) !important;
}}

.chips-label {{
    font-size: 0.76rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em;
    color: var(--muted); margin: 10px 0 6px 2px;
}}

/* ---------- Notice Banner ---------- */
.research-notice {{
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
    margin: 8px 0 14px; padding: 11px 16px; border-radius: 14px;
    background: var(--surface); backdrop-filter: blur(14px);
    border: 1px solid var(--border-strong);
    box-shadow: var(--shadow);
    color: var(--text); font-size: 0.90rem; font-weight: 500;
    animation: fadeUp 0.25s ease both;
}}
.research-notice-left {{ display: flex; align-items: center; gap: 10px; }}
.pulse-dot {{
    width: 9px; height: 9px; border-radius: 50%; background: var(--accent-2); flex-shrink: 0;
    box-shadow: 0 0 0 0 rgba(236, 72, 153, 0.55); animation: pulseDot 1.4s infinite;
}}
@keyframes pulseDot {{
    0% {{ box-shadow: 0 0 0 0 rgba(236, 72, 153, 0.55); }}
    70% {{ box-shadow: 0 0 0 8px rgba(236, 72, 153, 0); }}
    100% {{ box-shadow: 0 0 0 0 rgba(236, 72, 153, 0); }}
}}

/* ---------- 5-Step Progress Stepper ---------- */
.stepper-wrap {{
    background: var(--surface);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 16px 18px;
    margin: 10px 0 18px;
    box-shadow: var(--shadow);
    animation: fadeUp 0.25s ease both;
}}
.stepper-head {{
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    margin-bottom: 14px; flex-wrap: wrap;
}}
.stepper-title {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.95rem; font-weight: 600; color: var(--text);
}}
.stepper-detail {{
    font-size: 0.84rem; color: var(--muted);
}}
.stepper-grid {{
    display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px;
}}
@media (max-width: 760px) {{
    .stepper-grid {{ grid-template-columns: 1fr; }}
}}
.step-node {{
    display: flex; align-items: center; gap: 10px;
    padding: 10px 12px; border-radius: 12px;
    background: var(--surface-soft);
    border: 1px solid var(--border);
    transition: all 0.2s ease;
}}
.step-node.active {{
    background: var(--surface-solid);
    border-color: var(--accent-1);
    box-shadow: 0 0 0 2px var(--pill-bg);
}}
.step-node.done {{
    background: var(--success-bg);
    border-color: transparent;
}}
.step-node.error {{
    background: var(--error-bg);
    border-color: transparent;
}}
.step-badge {{
    width: 24px; height: 24px; border-radius: 999px; flex-shrink: 0;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.76rem; font-weight: 700;
    background: var(--surface); color: var(--muted); border: 1px solid var(--border);
}}
.step-node.active .step-badge {{
    background: linear-gradient(135deg, var(--accent-1), var(--accent-2));
    color: #FFFFFF; border: none;
}}
.step-node.done .step-badge {{
    background: #10B981; color: #FFFFFF; border: none;
}}
.step-node.error .step-badge {{
    background: #EF4444; color: #FFFFFF; border: none;
}}
.step-name {{
    font-size: 0.85rem; font-weight: 600; color: var(--text);
}}
.step-node.pending .step-name {{ color: var(--muted); }}

/* ---------- Landing Step Cards ---------- */
.section-head {{
    text-align: center; margin: 36px 0 20px;
}}
.section-head h3 {{
    font-size: 1.45rem; font-weight: 700; margin: 0 0 4px; color: var(--text);
}}
.section-head p {{
    color: var(--muted); font-size: 0.94rem; margin: 0;
}}
.glass-step {{
    background: var(--surface);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 18px 16px;
    height: 100%;
    box-shadow: var(--shadow);
    transition: transform 0.18s ease, border-color 0.18s ease;
}}
.glass-step:hover {{
    transform: translateY(-3px);
    border-color: var(--border-strong);
}}
.glass-step .step-num {{
    display: inline-block; font-size: 0.72rem; font-weight: 700;
    padding: 3px 9px; border-radius: 999px; margin-bottom: 10px;
    background: var(--pill-bg); color: var(--pill-text);
}}
.glass-step h4 {{ margin: 0 0 6px; font-size: 1.0rem; color: var(--text); }}
.glass-step p {{ margin: 0; font-size: 0.86rem; line-height: 1.5; color: var(--muted); }}

/* ---------- Report Insights & Cards ---------- */
.report-header {{
    margin: 8px 0 12px;
}}
.report-topic {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.65rem; font-weight: 700; letter-spacing: -0.02em;
    color: var(--text); margin: 0 0 10px;
}}
.insights-bar {{
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
}}
.stat-pill {{
    display: inline-flex; align-items: center; gap: 6px;
    padding: 6px 12px; border-radius: 999px;
    background: var(--surface); border: 1px solid var(--border);
    font-size: 0.82rem; font-weight: 600; color: var(--text-soft);
}}
.stat-pill.score {{
    background: var(--pill-bg); color: var(--pill-text); border-color: var(--border-strong);
}}

/* Report Glass Containers (safe Markdown inside!) */
.st-key-report_final,
.st-key-report_draft,
.st-key-report_critique {{
    background: var(--surface);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 26px 30px;
    box-shadow: var(--shadow);
    animation: fadeUp 0.35s ease both;
}}
.st-key-report_final .stMarkdown,
.st-key-report_draft .stMarkdown,
.st-key-report_critique .stMarkdown {{
    color: var(--text-soft) !important;
    line-height: 1.72 !important;
    font-size: 0.98rem !important;
}}
.st-key-report_final .stMarkdown h1,
.st-key-report_final .stMarkdown h2,
.st-key-report_final .stMarkdown h3,
.st-key-report_draft .stMarkdown h1,
.st-key-report_draft .stMarkdown h2,
.st-key-report_draft .stMarkdown h3,
.st-key-report_critique .stMarkdown h1,
.st-key-report_critique .stMarkdown h2,
.st-key-report_critique .stMarkdown h3 {{
    color: var(--text) !important;
    margin-top: 1.15em !important;
}}
.st-key-report_final .stMarkdown a,
.st-key-report_draft .stMarkdown a {{
    color: var(--accent-1) !important;
}}
.st-key-report_final .stMarkdown code,
.st-key-report_draft .stMarkdown code {{
    background: var(--code-bg) !important;
    color: var(--text) !important;
    padding: 2px 6px; border-radius: 6px;
}}

/* ---------- Tabs & Expanders ---------- */
[data-testid="stTabs"] [data-baseweb="tab-list"] {{
    gap: 6px; background: var(--surface); padding: 5px;
    border-radius: 14px; border: 1px solid var(--border);
    width: fit-content;
}}
[data-testid="stTabs"] button {{
    color: var(--muted) !important; font-weight: 600 !important;
    border-radius: 10px !important; padding: 6px 14px !important;
    font-size: 0.88rem !important;
}}
[data-testid="stTabs"] button[aria-selected="true"] {{
    background: linear-gradient(135deg, var(--accent-1), var(--accent-2)) !important;
    color: #FFFFFF !important;
}}
[data-testid="stTabs"] [data-baseweb="tab-highlight"],
[data-testid="stTabs"] [data-baseweb="tab-border"] {{
    display: none !important;
}}

[data-testid="stExpander"] {{
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    color: var(--text-soft) !important;
}}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] p {{
    color: var(--text-soft) !important;
}}

/* ---------- Source Cards ---------- */
.source-grid {{
    display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
    gap: 12px; margin-bottom: 16px;
}}
.source-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 14px 16px;
    display: flex; flex-direction: column; gap: 6px;
    transition: border-color 0.16s ease, transform 0.16s ease;
}}
.source-card:hover {{
    border-color: var(--border-strong);
    transform: translateY(-2px);
}}
.source-domain {{
    font-size: 0.74rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em;
    color: var(--pill-text); background: var(--pill-bg);
    padding: 2px 8px; border-radius: 999px; width: fit-content;
}}
.source-title {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.94rem; font-weight: 600; color: var(--text);
    text-decoration: none; line-height: 1.35;
}}
.source-title:hover {{ color: var(--accent-1); }}
.source-snippet {{
    font-size: 0.83rem; line-height: 1.5; color: var(--muted);
    display: -webkit-box; -webkit-line-clamp: 4; -webkit-box-orient: vertical; overflow: hidden;
}}

/* ---------- Footer ---------- */
.app-footer {{
    margin-top: 56px; padding-top: 20px; text-align: center;
    border-top: 1px solid var(--border);
    color: var(--muted); font-size: 0.83rem;
}}

@keyframes fadeUp {{
    from {{ opacity: 0; transform: translateY(10px); }}
    to {{ opacity: 1; transform: translateY(0); }}
}}
</style>
"""


def render_stepper(slot, active_idx: int, detail: str = "", status: str = "running"):
    """Render the 5-step progress tracker inside a Streamlit placeholder."""
    nodes_html = []
    for idx, (name, _) in enumerate(PIPELINE_STEPS):
        if status == "complete" or idx < active_idx:
            cls, badge = "done", "✓"
        elif idx == active_idx:
            cls = "error" if status == "error" else "active"
            badge = "!" if status == "error" else str(idx + 1)
        else:
            cls, badge = "pending", str(idx + 1)

        nodes_html.append(
            f'<div class="step-node {cls}">'
            f'<div class="step-badge">{badge}</div>'
            f'<div class="step-name">{html.escape(name)}</div>'
            f"</div>"
        )

    header_title = (
        "Research complete"
        if status == "complete"
        else ("Research paused due to an error" if status == "error" else "Agents working...")
    )
    safe_detail = html.escape(detail or (PIPELINE_STEPS[min(active_idx, 4)][1]))

    slot.markdown(
        f"""
        <div class="stepper-wrap">
            <div class="stepper-head">
                <div class="stepper-title">{header_title}</div>
                <div class="stepper-detail">{safe_detail}</div>
            </div>
            <div class="stepper-grid">{''.join(nodes_html)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_copy_button(text: str, theme_mode: str):
    """Render a one-click clipboard copy pill button matching Light/Dark/Auto."""
    payload = json.dumps(text).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    if theme_mode == "Dark":
        theme_css = "background: rgba(20, 24, 38, 0.92); color: #CBD5E1; border: 1px solid rgba(255, 255, 255, 0.14);"
    elif theme_mode == "Light":
        theme_css = "background: #FFFFFF; color: #334155; border: 1px solid rgba(15, 23, 42, 0.12);"
    else:
        theme_css = """
            background: #FFFFFF; color: #334155; border: 1px solid rgba(15, 23, 42, 0.12);
        }
        @media (prefers-color-scheme: dark) {
          #copy-btn {
            background: rgba(20, 24, 38, 0.92); color: #CBD5E1; border: 1px solid rgba(255, 255, 255, 0.14);
          }
        """

    st.iframe(
        f"""
        <style>
          html, body {{ margin: 0; padding: 0; background: transparent; }}
          #copy-btn {{
            width: 100%; height: 38px; border-radius: 12px; cursor: pointer;
            font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif;
            font-size: 13.5px; font-weight: 500;
            display: flex; align-items: center; justify-content: center; gap: 6px;
            transition: opacity 0.15s ease;
            {theme_css}
          }}
          #copy-btn:hover {{ opacity: 0.88; }}
        </style>
        <button id="copy-btn" onclick="copyReport()">📋 Copy report</button>
        <script>
          const text = {payload};
          function copyReport() {{
            const btn = document.getElementById('copy-btn');
            navigator.clipboard.writeText(text).then(() => {{
              btn.innerText = '✓ Copied!';
              setTimeout(() => btn.innerText = '📋 Copy report', 1800);
            }}).catch(() => {{
              btn.innerText = 'Use Download';
              setTimeout(() => btn.innerText = '📋 Copy report', 1800);
            }});
          }}
        </script>
        """,
        height=40,
    )


def run_pipeline(topic: str, progress_slot, tracker: dict) -> dict:
    """Execute the 5-step research pipeline while updating the visual stepper."""
    state = {}
    start_ts = time.perf_counter()

    tracker["step"] = 0
    render_stepper(progress_slot, 0, PIPELINE_STEPS[0][1], "running")
    search_agent = get_search_agent()
    search_results = search_agent.invoke(
        {"messages": f"Find recent, reliable and detailed information about: {topic}"}
    )
    state["search_results"] = to_text(search_results["messages"][-1].content)

    tracker["step"] = 1
    render_stepper(progress_slot, 1, PIPELINE_STEPS[1][1], "running")
    reader_agent = get_reader_agent()
    reader_results = reader_agent.invoke(
        {
            "messages": f"""Based on the following search results about '{topic}',
        pick the most relevant URL and scrape it for deeper content.\n\n
        Search Results: \n{state['search_results'][:800]}"""
        }
    )
    state["scraped_content"] = to_text(reader_results["messages"][-1].content)

    tracker["step"] = 2
    render_stepper(progress_slot, 2, PIPELINE_STEPS[2][1], "running")
    combined_research = (
        f"SEARCH RESULTS:\n {state['search_results']}",
        f"SCRAPED CONTENT:\n {state['scraped_content']}",
    )
    report = writer_chain.invoke(
        {"topic": topic, "research": combined_research, "report": None, "feedback": None}
    )
    state["report"] = to_text(report)

    tracker["step"] = 3
    render_stepper(progress_slot, 3, PIPELINE_STEPS[3][1], "running")
    improvements = critic_chain.invoke({"report": state["report"]})
    state["improvements"] = to_text(improvements)

    tracker["step"] = 4
    render_stepper(progress_slot, 4, PIPELINE_STEPS[4][1], "running")
    final_report = writer_chain.invoke(
        {"topic": None, "research": None, "report": state["report"], "feedback": state["improvements"]}
    )
    state["final_report"] = to_text(final_report)
    state["duration_s"] = round(time.perf_counter() - start_ts, 1)

    render_stepper(progress_slot, 5, f"Completed in {state['duration_s']}s", "complete")
    return state


# ---------------------------------------------------------------------------
# Page Setup & Session State
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Nova — Deep Research", page_icon="✦", layout="wide")

if "history" not in st.session_state:
    st.session_state.history = []
if "result" not in st.session_state:
    st.session_state.result = None
if "topic" not in st.session_state:
    st.session_state.topic = None
if "theme" not in st.session_state:
    st.session_state.theme = "Auto"

if st.session_state.pop("reset_view", False):
    st.session_state.result = None
    st.session_state.topic = None
    st.session_state.topic_input = ""

if "prefill_topic" in st.session_state:
    st.session_state.topic_input = st.session_state.pop("prefill_topic")

pending_run = st.session_state.pop("pending_run", None)

st.markdown(build_theme_css(st.session_state.theme), unsafe_allow_html=True)
st.markdown(
    """
    <div class="blob-bg" aria-hidden="true">
        <div class="blob blob-a"></div>
        <div class="blob blob-b"></div>
        <div class="blob blob-c"></div>
        <div class="blob blob-d"></div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Navbar
# ---------------------------------------------------------------------------

with st.container(key="navbar"):
    nav_left, nav_mid, nav_right = st.columns([3.2, 1.1, 1.9], vertical_alignment="center")
    with nav_left:
        st.markdown(
            """
            <div class="brand-row">
                <span class="brand-mark">✦ Nova<span class="grad-dot">.</span></span>
                <span class="brand-badge">Deep Research</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with nav_mid:
        if st.session_state.result or pending_run:
            if st.button("↺ New search", use_container_width=True, key="nav_new"):
                st.session_state.reset_view = True
                st.rerun()
    with nav_right:
        theme_labels = {"Auto": "◐ Auto", "Light": "☀ Light", "Dark": "🌙 Dark"}
        chosen_theme = st.segmented_control(
            "Theme",
            options=["Auto", "Light", "Dark"],
            default=st.session_state.theme,
            required=True,
            format_func=lambda x: theme_labels[x],
            label_visibility="collapsed",
            key="theme_control",
        )
        if chosen_theme and chosen_theme != st.session_state.theme:
            st.session_state.theme = chosen_theme
            st.rerun()


# ---------------------------------------------------------------------------
# Focus Mode Detection & Hero
# ---------------------------------------------------------------------------

is_focused = bool(st.session_state.result or pending_run)

if not is_focused:
    st.markdown(
        """
        <div class="hero">
            <div class="pill-tag">✦ Multi-agent research, synthesized in one click</div>
            <div class="hero-title">Ask anything.<br>Get a <span class="grad">real report</span> back.</div>
            <div class="hero-sub">
                Nova searches the live web, reads the best source in depth, drafts a report,
                critiques its own work, and rewrites it — cleanly structured and cited.
            </div>
        </div>
        <div class="marquee-wrap">
            <div class="marquee">
                <span>🔎 Live web search</span><span>📖 Deep reading</span><span>✍️ Auto-drafting</span>
                <span>🧠 Self-critique</span><span>✨ Polished output</span><span>⚡ Minutes, not hours</span>
                <span>🔎 Live web search</span><span>📖 Deep reading</span><span>✍️ Auto-drafting</span>
                <span>🧠 Self-critique</span><span>✨ Polished output</span><span>⚡ Minutes, not hours</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Search Bar (Enter-to-submit) + Starter & Recent Chips
# ---------------------------------------------------------------------------

with st.container(key="search_shell"):
    with st.form("search_form", clear_on_submit=False, border=False):
        col_in, col_btn = st.columns([5.2, 1.25], vertical_alignment="center")
        with col_in:
            topic_input = st.text_input(
                "topic",
                placeholder="Ask a research question or topic (press Enter to start)...",
                label_visibility="collapsed",
                key="topic_input",
            )
        with col_btn:
            submitted = st.form_submit_button("✦ Research", type="primary", use_container_width=True)

    if not is_focused:
        st.markdown('<div class="chips-label">Try an example</div>', unsafe_allow_html=True)
        starter_cols = st.columns(len(STARTER_TOPICS))
        for idx, example in enumerate(STARTER_TOPICS):
            with starter_cols[idx]:
                short_label = example if len(example) <= 28 else f"{example[:26]}…"
                if st.button(short_label, key=f"starter_{idx}", help=example, use_container_width=True):
                    st.session_state.prefill_topic = example
                    st.session_state.pending_run = example
                    st.rerun()

    if st.session_state.history:
        st.markdown('<div class="chips-label">Recent topics</div>', unsafe_allow_html=True)
        recent = list(reversed(st.session_state.history[-4:]))
        hist_cols = st.columns(4)
        for idx, item in enumerate(recent):
            with hist_cols[idx]:
                label = item["topic"] if len(item["topic"]) <= 24 else f"{item['topic'][:22]}…"
                if st.button(f"🗂 {label}", key=f"hist_{idx}", help=item["topic"], use_container_width=True):
                    st.session_state.result = item["state"]
                    st.session_state.topic = item["topic"]
                    st.session_state.prefill_topic = item["topic"]
                    st.rerun()

notice_slot = st.empty()

if submitted:
    cleaned_topic = (topic_input or "").strip()
    if not cleaned_topic:
        notice_slot.warning("Please enter a topic before starting.")
    else:
        st.session_state.pending_run = cleaned_topic
        st.rerun()


# ---------------------------------------------------------------------------
# Landing "How Nova thinks" (shown before first run)
# ---------------------------------------------------------------------------

if not is_focused:
    st.markdown(
        """
        <div class="section-head">
            <h3>How Nova thinks</h3>
            <p>Five specialized agent steps, running end-to-end.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    how_cards = [
        ("01", "Search", "Scans the live web via Tavily for recent, reliable sources."),
        ("02", "Read", "Selects the strongest URL and scrapes full article depth."),
        ("03", "Draft", "Synthesizes search snippets and scraped depth into a structured draft."),
        ("04", "Critique", "Scores the draft out of 10 and flags factual or structural gaps."),
        ("05", "Finalize", "Rewrites the report addressing critique feedback cleanly."),
    ]
    cols = st.columns(5)
    for col, (num, title, desc) in zip(cols, how_cards):
        with col:
            st.markdown(
                f"""
                <div class="glass-step">
                    <span class="step-num">STEP {num}</span>
                    <h4>{title}</h4>
                    <p>{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Pipeline Execution (runs right at the top in Focus Mode)
# ---------------------------------------------------------------------------

if pending_run:
    st.toast("Research started! Watch live progress below.", icon="🔎")
    notice_slot.markdown(
        """
        <div class="research-notice">
            <div class="research-notice-left">
                <span class="pulse-dot"></span>
                <span>Agents are researching your topic — live progress is updating right below.</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    progress_slot = st.empty()
    tracker = {"step": 0}
    try:
        result_state = run_pipeline(pending_run, progress_slot, tracker)
        st.session_state.result = result_state
        st.session_state.topic = pending_run
        st.session_state.history = [
            h for h in st.session_state.history if h["topic"].lower() != pending_run.lower()
        ]
        st.session_state.history.append(
            {
                "topic": pending_run,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "state": result_state,
            }
        )
        st.toast("Research complete! Report ready.", icon="✅")
        notice_slot.empty()
    except RateLimitError:
        render_stepper(progress_slot, tracker["step"], "Groq rate limit reached", "error")
        notice_slot.empty()
        st.error(
            "💸 Groq rate limit reached. Wait a few seconds and retry."
        )
    except Exception as exc:
        render_stepper(progress_slot, tracker["step"], "Step failed", "error")
        notice_slot.empty()
        st.error(f"Something went wrong while running the pipeline: {exc}")


# ---------------------------------------------------------------------------
# Results & Insights Bar
# ---------------------------------------------------------------------------

if st.session_state.result:
    state = st.session_state.result
    topic_title = st.session_state.topic or "Research Report"
    final_md = state.get("final_report", "_No final report available._")
    critique_md = state.get("improvements", "_No critique available._")
    stats = compute_report_stats(final_md)
    score = extract_critic_score(critique_md)

    pills = []
    if score:
        pills.append(f'<span class="stat-pill score">★ Critic Score: {html.escape(score)}</span>')
    pills.append(f'<span class="stat-pill">📝 {stats["words"]} words</span>')
    pills.append(f'<span class="stat-pill">⏱ {stats["read_mins"]} min read</span>')
    pills.append(f'<span class="stat-pill">🔗 {stats["url_count"]} sources cited</span>')
    if state.get("duration_s"):
        pills.append(f'<span class="stat-pill">⚡ {state["duration_s"]}s</span>')

    st.markdown(
        f"""
        <div class="report-header">
            <div class="report-topic">{html.escape(topic_title)}</div>
            <div class="insights-bar">{''.join(pills)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    act_dl, act_copy, act_raw, _spacer = st.columns([1.3, 1.15, 1.2, 2.8], vertical_alignment="center")
    with act_dl:
        st.download_button(
            "⬇ Download .md",
            data=final_md,
            file_name=safe_filename(topic_title),
            mime="text/markdown",
            use_container_width=True,
        )
    with act_copy:
        render_copy_button(final_md, st.session_state.theme)
    with act_raw:
        with st.popover("📄 Raw Markdown", use_container_width=True):
            st.code(final_md, language="markdown")

    tab_final, tab_draft, tab_critique, tab_research = st.tabs(
        ["✅ Final Report", "📝 Draft", "🧠 Critique", "📚 Raw Research"]
    )

    with tab_final:
        with st.container(key="report_final"):
            st.markdown(final_md)

    with tab_draft:
        with st.container(key="report_draft"):
            st.markdown(state.get("report", "_No draft available._"))

    with tab_critique:
        with st.container(key="report_critique"):
            st.markdown(critique_md)

    with tab_research:
        raw_search = state.get("search_results", "")
        sources = parse_search_sources(raw_search)
        if sources:
            cards_html = []
            for src in sources:
                safe_url = html.escape(src["url"], quote=True)
                safe_title = html.escape(src["title"])
                safe_domain = html.escape(src["domain"] or "web")
                safe_snip = html.escape(src["snippet"]) if src["snippet"] else "No preview snippet available."
                title_el = (
                    f'<a class="source-title" href="{safe_url}" target="_blank" rel="noopener noreferrer">{safe_title} ↗</a>'
                    if src["url"]
                    else f'<div class="source-title">{safe_title}</div>'
                )
                cards_html.append(
                    f"""
                    <div class="source-card">
                        <span class="source-domain">{safe_domain}</span>
                        {title_el}
                        <div class="source-snippet">{safe_snip}</div>
                    </div>
                    """
                )
            st.markdown(f'<div class="source-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)
        else:
            st.info("No structured web sources were extracted.")

        with st.expander("📖 Deep-read scraped content", expanded=False):
            st.markdown(state.get("scraped_content", "_No scraped content._"))
        with st.expander("🧾 Raw search agent output", expanded=False):
            st.markdown(raw_search or "_No search results._")


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="app-footer">
        <div>✦ Nova · Multi-agent deep research built with LangChain, Groq, Tavily &amp; Streamlit</div>
        <div style="margin-top:6px;">Made with ♥ by <strong>Deepanshu Tevathiya</strong></div>
    </div>
    """,
    unsafe_allow_html=True,
)
