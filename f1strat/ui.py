"""Small Streamlit helpers shared by the app's pages (charts live in :mod:`f1strat.echarts`)."""

from __future__ import annotations

import streamlit as st


def keep(key: str, options, multi: bool = False) -> None:
    """Drop a stored widget value that is no longer among the options (e.g. after changing race)."""
    if key not in st.session_state:
        return
    v = st.session_state[key]
    if multi:
        kept = [x for x in v if x in options]
        if kept != list(v):
            st.session_state[key] = kept
    elif v not in options:
        del st.session_state[key]
