"""The page's own look: the product header, the clinic band and the style sheet.

Every piece of markup here is written in this file; the only values put into it are the clinic constants and,
in the risk card, numbers and texts that go through html.escape first.
"""

from html import escape

import streamlit as st

from src.core.constants import TENANT_NAMES, TENANT_PREFIX
from src.core.schemas import RDLPrognosis, TenantID

PERCENT = 100

BRAND_HTML = """
<header class="am-brand">
  <div class="am-mark" aria-hidden="true"></div>
  <div>
    <p class="am-name">AegisMed</p>
    <p class="am-tag">Clinical answers from your clinic's own records</p>
  </div>
</header>
"""

# Each clinic's colour, used on its band and its letter tile: cobalt and amber stay apart for colour-blind
# readers, and the letter says the same thing without colour.
STYLE = """
<style>
.stMainBlockContainer { max-width: 62rem; padding-top: 2.25rem; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stDecoration"] { display: none; }
[data-testid="stCaptionContainer"] { color: #46585C; opacity: 1; }
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p { font-size: 0.95rem; }

.am-brand { display: flex; align-items: center; gap: 0.85rem; margin-bottom: 0.25rem; }
.am-mark { width: 2.6rem; height: 2.6rem; flex: none; background: center / contain no-repeat
  url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E\
%3Cpath d='M16 2.5 4.5 6.8v8.4c0 7.1 4.9 12.6 11.5 14.3 6.6-1.7 11.5-7.2 11.5-14.3V6.8Z' fill='%230B7A75'/%3E\
%3Cpath d='M14 9.5h4v4.5h4.5v4H18v4.5h-4V18H9.5v-4H14Z' fill='white'/%3E%3C/svg%3E"); }
.am-name { margin: 0; font-size: 1.75rem; font-weight: 700; letter-spacing: -0.02em; line-height: 1.1; }
.am-tag { margin: 0; color: #46585C; font-size: 1rem; }

.st-key-clinic_band { padding: 0.85rem 1.25rem; border-radius: 0.9rem; border: 1px solid #CFE0DE;
  border-left-width: 0.6rem; }
.st-key-clinic_band:has(.am-clinic-A) { background: #EEF2FB;
  border-color: #C9D5EF; border-left-color: #2D4E9E; }
.st-key-clinic_band:has(.am-clinic-B) { background: #FBF1E7;
  border-color: #EDD5BE; border-left-color: #A4520E; }
.am-band { display: flex; align-items: center; gap: 1rem; }
.am-monogram { width: 4rem; height: 4rem; flex: none;
  display: grid; place-items: center; border-radius: 0.9rem;
  color: #FFFFFF; font-size: 2.1rem; font-weight: 700; }
.am-clinic-A .am-monogram { background: #2D4E9E; }
.am-clinic-B .am-monogram { background: #A4520E; }
.am-clinic { margin: 0; font-size: 1.3rem; font-weight: 700; line-height: 1.25; }
.am-scope { margin: 0.15rem 0 0; color: #3B4C50; font-size: 0.95rem; }

[data-baseweb="tab-list"] { gap: 0.5rem; }
.stApp [data-testid="stTab"] p { font-size: 1.02rem; font-weight: 600; }
/* Streamlit draws labels, options, buttons, badges and inline code smaller; this text stays 16px+. */
.stApp [data-testid="stWidgetLabel"] p, .stApp [data-testid="stRadioOption"] p, .stApp button p,
.stApp summary p, .stApp [data-testid="stMarkdownContainer"] code, .stApp input, .stApp textarea,
.stApp [data-testid="stFileUploaderDropzoneInstructions"] span, .stApp [data-testid="stFileChip"] div,
.stApp [data-testid="stMetricLabel"] p, .stApp [data-testid="stTable"] :is(th, td) { font-size: 0.95rem; }
/* The clinic list and the help tips open outside the app container. */
[role="listbox"] [role="option"], [role="listbox"] [role="option"] div,
[data-testid="stTooltipContent"] p { font-size: 0.95rem; }
/* A badge sets its size inline, so only !important reaches it. */
.stApp .stMarkdownBadge { font-size: 0.95rem !important; }

[data-testid="stChatMessage"] { padding: 0.9rem 1rem; }
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) { background: #F1F4F5; }
[data-testid="stChatMessageAvatarCustom"] { background: #0B7A75; color: #FFFFFF; }
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"])
  [data-testid="stChatMessageAvatarCustom"] { background: #46585C; }

.st-key-starters button, .st-key-follow_ups button, .st-key-insight_examples button {
  background: #FFFFFF; border: 1px solid #A9CBC7; color: #0A5F5B; min-height: 2.6rem; }
.st-key-starters button:hover, .st-key-follow_ups button:hover, .st-key-insight_examples button:hover {
  background: #EEF6F5; border-color: #0B7A75; color: #084C49; }

.st-key-composer { background: #F7FBFA; }
[class*="st-key-source_"] { background: #FBFDFD; }

.am-risk { border: 1px solid #CFE0DE; border-left: 0.45rem solid var(--am-risk); border-radius: 0.8rem;
  padding: 0.9rem 1.1rem; background: #FFFFFF; }
.am-risk-high { --am-risk: #B42318; --am-risk-tint: #FDECEA; }
.am-risk-low { --am-risk: #1F7A4D; --am-risk-tint: #E8F5EE; }
.am-risk-head { display: flex; justify-content: space-between; gap: 1rem; color: #3B4C50; font-weight: 600; }
.am-risk-body { display: flex; align-items: baseline; gap: 0.75rem; margin: 0.3rem 0 0.55rem; }
.am-risk-value { font-size: 2.4rem; font-weight: 700; line-height: 1; color: var(--am-risk); }
.am-risk-label { padding: 0.15rem 0.6rem; border-radius: 1rem; background: var(--am-risk-tint);
  color: var(--am-risk); font-weight: 700; }
.am-risk-track { height: 0.6rem; border-radius: 0.3rem; background: #E4ECEB; overflow: hidden; }
.am-risk-fill { height: 100%; background: var(--am-risk); }
.am-risk-model { margin-top: 0.45rem; color: #46585C; font-size: 0.95rem; }

@media (max-width: 640px) {
  .am-monogram { width: 3rem; height: 3rem; font-size: 1.6rem; }
  .am-clinic { font-size: 1.1rem; }
}
@media (prefers-reduced-motion: reduce) {
  * { animation: none !important; transition: none !important; }
}
</style>
"""


def inject_style() -> None:
    st.html(STYLE)


def render_brand() -> None:
    st.html(BRAND_HTML)


def band_html(tenant: TenantID) -> str:
    """The clinic band's tile and text: the clinic's letter, name and what its answers may use."""
    letter = TENANT_PREFIX[tenant]
    return (
        f'<div class="am-band am-clinic-{escape(letter)}">'
        f'<div class="am-monogram" aria-hidden="true">{escape(letter)}</div>'
        f'<div><p class="am-clinic">{escape(TENANT_NAMES[tenant])}</p>'
        '<p class="am-scope">Answers use only this clinic\'s records and shared medical literature.</p></div>'
        "</div>"
    )


def risk_card_html(prognosis: RDLPrognosis) -> str:
    """The readmission risk as a card: the percentage, the level in words and a bar of the same length."""
    risk = prognosis.readmission_risk
    level = "high" if prognosis.label == "High" else "low"
    percent = round(risk * PERCENT)
    return (
        f'<div class="am-risk am-risk-{level}">'
        '<div class="am-risk-head"><span>30-day readmission risk</span>'
        f"<span>Patient {escape(prognosis.patient_id)}</span></div>"
        f'<div class="am-risk-body"><span class="am-risk-value">{risk:.0%}</span>'
        f'<span class="am-risk-label">{escape(prognosis.label)} risk</span></div>'
        f'<div class="am-risk-track" role="meter" aria-label="Predicted readmission risk" aria-valuemin="0" '
        f'aria-valuemax="{PERCENT}" aria-valuenow="{percent}">'
        f'<div class="am-risk-fill" style="width: {risk * PERCENT:.1f}%"></div></div>'
        f'<div class="am-risk-model">Predicted by {escape(prognosis.model)}</div>'
        "</div>"
    )
