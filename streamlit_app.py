"""Starts the site and accepts GitHub's return to /auth/callback."""

import streamlit as st
from starlette.routing import Route

from app.site import github_callback

app = st.App(
    "streamlit_page.py",
    routes=[Route("/auth/callback", github_callback)],
)
