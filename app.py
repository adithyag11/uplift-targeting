"""Uplift campaign targeting app. Run with ``streamlit run app.py``."""

import streamlit as st

st.set_page_config(page_title="Uplift campaign targeting", page_icon="📬", layout="wide")

pages = [
    st.Page("app_pages/overview.py", title="Overview: A/B results", icon="📊", default=True),
    st.Page("app_pages/models.py", title="Model comparison", icon="📈"),
    st.Page("app_pages/simulator.py", title="Targeting simulator", icon="🎯"),
    st.Page("app_pages/lookup.py", title="Customer lookup", icon="🔎"),
]
st.navigation(pages).run()
