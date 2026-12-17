"""CodeAI web UI.

    streamlit run ui/app.py

This file is the frame around every page: theme, navigation, quick find, the
connection to the API and the list of recent chats. The pages themselves are
in views/. It runs again, top to bottom, on every interaction; see store.py
for what survives that.

Configuration comes from the environment, so the same file runs on a laptop
and inside the Compose stack:

    CODEAI_API_URL   default http://127.0.0.1:8000
    CODEAI_API_KEY   the API's bearer key, if it has one
"""

from __future__ import annotations

from pathlib import Path

import components as ui
import store
import streamlit as st
from api_client import APIError
from finder import finder
from formatting import plain, short_name

HERE = Path(__file__).resolve().parent
RECENT_CHATS = 6

PAGES = [
    st.Page(store.ASK, title="Ask", icon=":material/forum:", default=True),
    st.Page(store.REPOSITORIES, title="Repositories", icon=":material/folder_open:"),
    st.Page(store.REVIEWS, title="Reviews", icon=":material/rate_review:"),
    st.Page(store.ACTIVITY, title="Activity", icon=":material/history:"),
    st.Page(store.SETTINGS, title="Settings", icon=":material/settings:"),
]

page = st.navigation(PAGES, position="hidden")  # drawn below, under quick find
icon = str(HERE / "static" / "icon.svg")
st.set_page_config(
    page_title=f"{page.title} · CodeAI",
    page_icon=icon,
    layout="wide",
    initial_sidebar_state=276,
    # Streamlit offers the light and dark choice only in a menu that has an entry.
    menu_items={"About": "CodeAI answers questions about a codebase and cites the lines."},
)
st.html(HERE / "styles.css")
st.logo(icon, size="large")

store.init()
state = st.session_state

# Menus and dialogs are drawn outside the app's own element, where colours would
# follow the operating system instead of the theme picked in the menu.
overrides = f":root{{color-scheme:{st.context.theme.type or 'light dark'}}}"
if state["solid"]:
    overrides += (
        ":root:root{--glass:var(--sheet);--blur:none}"
        ':root:root :is([data-testid="stChatInput"],[data-testid="stDialog"])>div'
        "{background:var(--sheet)}"
    )
st.html(f"<style>{overrides}</style>")

if flash := state.pop("flash", None):
    st.toast(flash, icon=":material/check_circle:", duration=4)


def connection_problem() -> tuple[str, str] | None:
    """(headline, detail) if the API cannot be used; also loads repositories."""
    try:
        client = store.client()
        if not client.health():
            return f"Cannot reach the API at `{state['api_url']}`", ""
        state["repos"] = client.repositories()
    except APIError as exc:
        if exc.status in (401, 403):
            return f"{exc.title}: the API needs a valid key", exc.detail
        return exc.title, exc.detail or "Check the address and key under Settings."
    return None


def recent_chats() -> None:
    threads = [t for t in state["threads"] if t["turns"]][:RECENT_CHATS]
    if not threads:
        return
    with st.container(key="recent", gap=None):
        ui.html('<p class="ca-label">Recent chats</p>')
        for index, thread in enumerate(threads):
            is_open = page.title == "Ask" and thread is store.current_thread()
            if st.button(
                plain(thread["turns"][0]["question"][:80]),
                key=f"recent_{'open' if is_open else 'item'}_{index}",
                type="tertiary",
                width="stretch",
                help=plain(short_name(thread["repo"])),
            ):
                store.open_thread(thread)
                st.switch_page(store.ASK)


problem = connection_problem()

with st.sidebar:
    find = not problem and st.button(
        "Find", key="find", icon=":material/search:", shortcut="Mod+K", width="stretch"
    )
    with st.container(key="nav", gap=None):
        for entry in PAGES:
            mark = "open" if entry.title == page.title else "item"
            with st.container(key=f"nav_{mark}_{entry.title.lower()}"):
                st.page_link(entry, width="stretch")
    if not problem:
        recent_chats()
    host = state["api_url"].partition("://")[2] or state["api_url"]
    with st.container(key="connection"):
        ui.html(
            ui.dot("bad", "Not connected")
            if problem
            else ui.dot("ok", "Connected") + f'<span class="ca-host">{ui.esc(host)}</span>'
        )

if problem and page.title != "Settings":
    with st.container(key="sheet_offline"):
        st.error(problem[0])
        if problem[1]:
            st.caption(problem[1])
        else:
            st.markdown("Start the API from the project folder, then try again:")
            st.code("python scripts/serve.py --memory", language="powershell")
        with st.container(horizontal=True):
            if st.button("Try again", type="primary"):
                st.rerun()
            if st.button("Connection settings"):
                st.switch_page(store.SETTINGS)
    st.stop()

if find:
    finder(PAGES)

page.run()
