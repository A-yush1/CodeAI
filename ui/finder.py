"""Quick find: Ctrl+K, a few letters, Enter."""

from __future__ import annotations

from typing import Any

import store
import streamlit as st
from api_client import APIError
from formatting import job_subject, repository_names


def _places(pages: list[Any]) -> dict[str, tuple[str, Any]]:
    """Everything that can be opened: what it is called -> (kind, the thing itself)."""
    state = st.session_state
    places: dict[str, tuple[str, Any]] = {page.title: ("page", page) for page in pages}
    ready = store.ready_repositories()
    for repo_id, name in repository_names(ready.values()).items():
        places[f"Ask about {name}"] = ("repo", repo_id)
    for thread in state["threads"]:
        if thread["turns"]:
            places.setdefault(f"Chat: {thread['turns'][0]['question'][:80]}", ("chat", thread))
    try:
        for job in store.client().jobs(kind="review", limit=30):
            subject = job_subject(job, state["subjects"])
            places.setdefault(f"Review of {subject}", ("review", job["id"]))
    except APIError:
        pass  # the pages and repositories are still worth listing
    return places


@st.dialog("Go to")
def finder(pages: list[Any]) -> None:
    places = _places(pages)
    chosen = st.selectbox(
        "Go to",
        list(places),
        index=None,
        placeholder="Page, repository, chat or review",
        label_visibility="collapsed",
        key="finder_choice",
    )
    st.caption("Type a few letters, then press Enter.")
    if not chosen:
        return
    kind, target = places[chosen]
    if kind == "page":
        st.switch_page(target)
    if kind == "review":
        st.session_state["open_review"] = target
        st.switch_page(store.REVIEWS)
    if kind == "repo":
        store.open_repository(target)
        store.open_thread(None)
    else:
        store.open_thread(target)
    st.switch_page(store.ASK)
