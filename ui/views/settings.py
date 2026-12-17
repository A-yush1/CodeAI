"""Settings: the connection, the look, and whether every part is working."""

from __future__ import annotations

from typing import Any

import components as ui
import store
import streamlit as st
from api_client import APIError, CodeAIClient
from formatting import plain

state = st.session_state

SHORTCUTS = (("Go to a page, repository, chat or review", "Ctrl K"), ("New chat", "N"))


def save(url: str, key: str) -> None:
    """Keep a new address only once something there answers as a CodeAI API."""
    with st.spinner("Connecting"):
        try:
            client = CodeAIClient(url, key)
            if not client.health():
                st.error(f"No CodeAI API answered at {plain(url)}. Nothing was changed.")
                return
            client.repositories()  # the health check needs no key, this does
        except APIError as exc:
            st.error(f"{plain(str(exc))}. Nothing was changed.")
            return
    state["api_url"], state["api_key"] = url, key
    store.notify(f"Connected to {plain(url.partition('://')[2] or url)}")
    st.rerun()


def connection() -> None:
    ui.section("Connection")
    with st.form("connection_form", border=False):
        url = st.text_input("API URL", state["api_url"])
        # Never filled in: a value sent to the page can be read by whoever opens it.
        key = st.text_input(
            "API key",
            type="password",
            placeholder="A key is set. Type to replace it." if state["api_key"] else "None",
            help="Only needed if the server sets API_KEY. Kept for this browser tab only.",
        )
        forget = bool(state["api_key"]) and st.checkbox("Remove the saved key")
        if st.form_submit_button("Save", type="primary"):
            save(url.strip(), "" if forget else key.strip() or state["api_key"])


def appearance() -> None:
    ui.section("Appearance")

    def changed() -> None:
        state["solid"] = state["solid_toggle"]

    st.toggle(
        "Solid surfaces instead of glass",
        state["solid"],
        key="solid_toggle",
        on_change=changed,
        help="Easier to read for some, and lighter work for a slow computer or a remote desktop.",
    )
    st.caption("Light, dark or the system's choice: use the menu at the top right of the page.")


def shortcuts() -> None:
    ui.section("Keyboard")
    ui.html(
        f'<div class="ca-keys">{ui.facts((what, f"<kbd>{key}</kbd>") for what, key in SHORTCUTS)}'
        "</div>"
    )


def health() -> None:
    ui.section("System status")
    try:
        report = store.client().readiness()
    except APIError:
        st.error(f"Cannot reach the API at `{state['api_url']}`")
        return
    checks: dict[str, Any] = report.get("checks", {})

    def check(name: str) -> str:
        part = checks.get(name, {})
        if part.get("ok"):
            return ui.dot("ok", "Working")
        return ui.dot("bad", f"Down ({part['error']})" if part.get("error") else "Down")

    model = {
        "closed": ("ok", "Working"),
        "half_open": ("warn", "Recovering"),
        "open": ("bad", "Paused after repeated errors"),
        "n/a": ("idle", "Offline mode, no language model"),
    }.get(str(checks.get("llm", {}).get("circuit", "")).lower(), ("idle", "Unknown"))
    spaces = checks.get("workspaces", {})
    ui.html(
        ui.facts(
            [
                ("Database", check("database")),
                ("Search index", check("vector_store")),
                ("Background workers", check("workers")),
                ("Language model", ui.dot(*model)),
                (
                    "Repositories in memory",
                    f"{len(spaces.get('cached', []))} of {ui.esc(spaces.get('capacity', '–'))}",
                ),
            ]
        )
    )
    if model[1].startswith("Offline"):
        st.caption(
            "In offline mode answers quote the best search result. For written answers, set "
            "GROQ_API_KEY in .env and start the API without --echo."
        )
    st.button("Check again", icon=":material/refresh:")


ui.page_header("Settings", "The server this page talks to, and how the page looks.")
with st.container(key="settings"):
    for part in (connection, health, appearance, shortcuts):
        with st.container(key=f"sheet_{part.__name__}"):
            part()
