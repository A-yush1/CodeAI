"""What the UI remembers between reruns.

Streamlit's model, which everything here follows from: the whole script
re-runs from top to bottom on every interaction, and nothing survives a
rerun except what is put in `st.session_state`. A widget's own value is
dropped as soon as a page that does not draw it is shown, so anything two
pages share lives under its own key, set up once in `init`.
"""

from __future__ import annotations

import os
from typing import Any

import streamlit as st
from api_client import APIError, CodeAIClient

ASK, REPOSITORIES, REVIEWS, ACTIVITY, SETTINGS = (
    f"views/{name}.py" for name in ("ask", "repositories", "reviews", "activity", "settings")
)


def init() -> None:
    state = st.session_state
    # 127.0.0.1 rather than localhost: the API listens on IPv4 only, and
    # Windows tries IPv6 first, which delays every new connection.
    state.setdefault("api_url", os.environ.get("CODEAI_API_URL", "http://127.0.0.1:8000"))
    state.setdefault("api_key", os.environ.get("CODEAI_API_KEY", ""))
    state.setdefault("repos", [])  # refreshed by app.py on every run
    state.setdefault("repo", st.query_params.get("repo"))
    state.setdefault("threads", [])  # newest first
    state.setdefault("thread", None)  # the open one; None is a new, empty chat
    state.setdefault("subjects", {})  # job id -> what it is about
    state.setdefault("folders", {})  # repo id -> the local path it was added from
    state.setdefault("cancelling", set())  # jobs asked to stop that have not yet
    state.setdefault("solid", False)  # solid surfaces instead of glass


@st.cache_resource
def _connect(url: str, key: str) -> CodeAIClient:
    """One HTTP client per (url, key), reused across reruns.

    cache_resource rather than session_state: the client holds a connection
    pool, and pooling only helps if the same object is reused.
    """
    return CodeAIClient(url, key)


def client() -> CodeAIClient:
    return _connect(st.session_state["api_url"], st.session_state["api_key"])


@st.cache_data(ttl=60, show_spinner=False)
def _circuit(url: str, key: str) -> str:
    try:
        return str(_connect(url, key).readiness()["checks"]["llm"]["circuit"])
    except (APIError, KeyError, TypeError):
        return ""


def offline_mode() -> bool:
    """True if the server runs without a language model and only quotes search results."""
    return _circuit(st.session_state["api_url"], st.session_state["api_key"]) == "n/a"


def notify(message: str) -> None:
    """Show a toast on the next run.

    A message shown just before `st.rerun()` is wiped by the rerun, so it is
    carried across and shown exactly once, by app.py.
    """
    st.session_state["flash"] = message


# ---------------------------------------------------------------- repositories


def ready_repositories() -> dict[str, dict[str, Any]]:
    return {r["repo_id"]: r for r in st.session_state["repos"] if r["status"] == "ready"}


def current_repository() -> dict[str, Any] | None:
    """The chosen repository in whatever state it is, or the first ready one if it is gone.

    A repository that is being updated is not ready for a while. Moving on to
    another one then would send the next question to the wrong code.
    """
    known = {r["repo_id"]: r for r in st.session_state["repos"]}
    if st.session_state["repo"] not in known:
        st.session_state["repo"] = next(iter(ready_repositories()), None)
    return known.get(st.session_state["repo"])


def open_repository(repo_id: str) -> None:
    if st.session_state["repo"] != repo_id:
        st.session_state["repo"] = repo_id
        st.session_state["thread"] = None


# ---------------------------------------------------------------- conversations


def current_thread() -> dict[str, Any] | None:
    thread = st.session_state["thread"]
    return thread if thread and thread["repo"] == st.session_state["repo"] else None


def new_thread(repo_id: str) -> dict[str, Any]:
    thread: dict[str, Any] = {"repo": repo_id, "session": None, "turns": [], "spend": None}
    st.session_state["threads"].insert(0, thread)
    st.session_state["thread"] = thread
    return thread


def open_thread(thread: dict[str, Any] | None) -> None:
    st.session_state["thread"] = thread
    if thread:
        st.session_state["repo"] = thread["repo"]


def restore_thread(repo_id: str) -> None:
    """Reopen the conversation named in the address bar after a page reload.

    The API keeps the questions and answers but not the search steps, and
    only the most recent few, so a restored chat says that it is partial.
    """
    session_id = st.query_params.get("chat")
    if not session_id or st.session_state["threads"] or st.query_params.get("repo") != repo_id:
        return
    try:
        saved = client().session(session_id)
    except APIError:
        return
    if not saved["turns"]:
        return
    thread = new_thread(repo_id)
    thread["session"] = session_id
    thread["spend"] = (saved["spent_usd"], saved["budget_usd"])
    thread["restored"] = True
    thread["turns"] = [
        {"question": t["question"], "answer": t["answer"], "ok": True, "cost_usd": t["cost_usd"]}
        for t in saved["turns"]
    ]
