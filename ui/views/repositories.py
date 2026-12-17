"""Repositories: what has been indexed, and keeping it current."""

from __future__ import annotations

from typing import Any

import components as ui
import jobs
import store
import streamlit as st
from api_client import APIError
from formatting import error_text, short_name

REFRESH_SECONDS = 3
HEADINGS = (
    "<span>Repository</span><span>Status</span>"
    '<span class="ca-num">Files</span><span class="ca-num ca-extra">Symbols</span>'
    '<span class="ca-num ca-extra">Call links</span><span class="ca-commit">Commit</span>'
)

state = st.session_state


def is_busy(repo: dict[str, Any]) -> bool:
    return repo["status"] not in ("ready", "failed")


def cells(repo: dict[str, Any]) -> str:
    url = (repo.get("source_url") or "").removesuffix(".git")
    place = (
        url.partition("://")[2] if url else state["folders"].get(repo["repo_id"], "Local folder")
    )
    counted = repo["file_count"] > 0
    numbers = "".join(
        f'<span class="ca-num{extra}">{f"{repo[key]:,}" if counted else "–"}</span>'
        for key, extra in (
            ("file_count", ""),
            ("symbol_count", " ca-extra"),
            ("edge_count", " ca-extra"),
        )
    )
    commit = f"<code>{ui.esc(repo['commit_sha'][:7])}</code>" if repo.get("commit_sha") else "–"
    status = (
        ui.dot("busy", "Indexing") if repo["status"] == "running" else ui.status(repo["status"])
    )
    return (
        f'<div class="ca-row"><span class="ca-name"><b>{ui.esc(short_name(repo["repo_id"]))}</b>'
        f'<small title="{ui.esc(place)}">{ui.esc(place)}</small></span>'
        f"<span>{status}</span>{numbers}"
        f'<span class="ca-commit">{commit}</span></div>'
    )


def manage(repo: dict[str, Any], index: int) -> None:
    """The row's menu. What it starts is shown by the page, once the table is drawn."""
    source = repo.get("source_url") or state["folders"].get(repo["repo_id"])
    if not source:
        # The API does not send a local folder's path back.
        actions = ["Add the folder again"]
    elif repo["status"] == "failed":
        actions = ["Try again"]
    else:
        actions = ["Update", "Rebuild from scratch"]
    chosen = st.menu_button(
        "Manage", actions, type="tertiary", key=f"manage_{index}", disabled=is_busy(repo)
    )
    if chosen is None:
        return
    state.pop("indexing", None)
    if source is None or jobs.start_indexing(
        source, force=chosen == "Rebuild from scratch", update=chosen != "Try again"
    ):
        state["show_dialog"] = True
        st.rerun()


def totals(repos: list[dict[str, Any]]) -> None:
    ready = [r for r in repos if r["status"] == "ready"]
    if len(ready) < 2:
        return
    ui.html(
        ui.facts(
            [
                ("Ready to ask about", f"{len(ready)} of {len(repos)}"),
                ("Files", f"{sum(r['file_count'] for r in ready):,}"),
                ("Symbols", f"{sum(r['symbol_count'] for r in ready):,}"),
                ("Call links", f"{sum(r['edge_count'] for r in ready):,}"),
            ],
            across=True,
        )
    )


def listing() -> None:
    if state.get("repos_live"):
        try:
            state["repos"] = store.client().repositories()
        except APIError as exc:
            st.error(str(exc))
            return
    repos = state["repos"]
    if state.get("repos_live", False) != any(map(is_busy, repos)):
        # The fragment's timer is fixed when the page runs, so starting or
        # stopping it takes a full run.
        state["repos_live"] = any(map(is_busy, repos))
        st.rerun()
    totals(repos)
    with st.container(key="repo_table", gap=None):
        ui.html(f'<div class="ca-row ca-th">{HEADINGS}</div>')
        for index, repo in enumerate(repos):
            with st.container(key=f"repo_row_{index}", gap=None):
                with st.container(horizontal=True, vertical_alignment="center", wrap=False):
                    ui.html(cells(repo))
                    with st.container(
                        key=f"repo_actions_{index}", horizontal=True, wrap=False, width=186
                    ):
                        if repo["status"] == "ready" and st.button("Ask", key=f"ask_{index}"):
                            store.open_repository(repo["repo_id"])
                            st.switch_page(store.ASK)
                        manage(repo, index)
                if repo["status"] == "failed" and repo.get("last_error"):
                    ui.html(f'<p class="ca-rowerror">{ui.esc(error_text(repo["last_error"]))}</p>')


with st.container(key="page_head", horizontal=True, vertical_alignment="center"):
    ui.page_header("Repositories", "Code you can ask questions about.")
    if st.button("Add repository", type="primary", icon=":material/add:"):
        state.pop("indexing", None)
        state["show_dialog"] = True

if state["repos"]:
    st.fragment(listing, run_every=REFRESH_SECONDS if state.get("repos_live") else None)()
else:
    with st.container(key="sheet_empty"):
        ui.empty("No repositories yet", "Add a GitHub URL or a folder on the server, and ask away.")

if state.pop("show_dialog", False):
    jobs.repository_dialog()
