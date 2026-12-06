"""AegisMed: the clinical assistant's web page for two clinics. One clinic's data never reaches the other's
answers.

Run it from the repo root, with the gateway at API_URL: python -m streamlit run ui/app.py

The header holds the clinic switcher and the model toggle on a band in the clinic's colour; below it are three
tabs: Ask (the clinical chat), Lab report and Clinic insights. Each tab keeps its results per clinic and shows
only the selected clinic's.
"""

from typing import get_args

import streamlit as st

from src.core.constants import TENANT_NAMES, TENANTS
from src.core.schemas import Mode, TenantID
from ui.chat import render_ask_tab
from ui.insights import render_insights_panel
from ui.lab import render_lab_panel
from ui.theme import band_html, inject_style, render_brand

MODES = get_args(Mode)
MODE_LABELS = {"CLOUD_NIM": "Cloud (NVIDIA)", "AIRGAPPED_LOCAL": "On-site"}
MODE_HELP = (
    "Cloud: questions go to NVIDIA's cloud model after personal details are removed. "
    "On-site: questions stay on this network and a local model answers. "
    "This applies to the Ask tab; lab reports and insights follow the server's own setting."
)
# Plain tab names: an icon in a tab label is read out by screen readers as its name.
TABS = ["Ask", "Lab report", "Clinic insights"]


def main() -> None:
    st.set_page_config(page_title="AegisMed", page_icon=":material/health_and_safety:", layout="centered")
    inject_style()
    render_brand()
    tenant, mode = render_clinic_band()
    ask_tab, lab_tab, insights_tab = st.tabs(TABS)
    with ask_tab:
        render_ask_tab(tenant, mode)
    with lab_tab:
        render_lab_panel(tenant, mode)
    with insights_tab:
        render_insights_panel(tenant, mode)


def render_clinic_band() -> tuple[TenantID, Mode]:
    """The selected clinic in its colour, with the clinic switcher and the model toggle beside it."""
    with st.container(key="clinic_band"):
        clinic_column, switch_column, mode_column = st.columns([5, 3, 2], vertical_alignment="center")
        tenant = switch_column.selectbox(
            "Clinic", TENANTS, key="tenant", format_func=TENANT_NAMES.__getitem__
        )
        mode = mode_column.radio(
            "Model",
            MODES,
            key="mode",
            format_func=MODE_LABELS.__getitem__,
            help=MODE_HELP,
        )
        with clinic_column:
            st.html(band_html(tenant))
    return tenant, mode


main()
