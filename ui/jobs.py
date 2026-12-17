"""Starting background work and following it live.

Indexing and reviews run on the server. The UI only watches, so closing a
dialog or the whole tab never stops a job, and opening it again picks up
wherever the job has got to.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import components as ui
import store
import streamlit as st
from api_client import APIError
from formatting import clean_source, error_text, short_name


def follow(job_id: str, steps: Sequence[tuple[str, str]]) -> dict[str, Any] | None:
    """Draw a job's progress from its event stream until it ends.

    Returns None if the stream broke off first. The error is then on screen,
    and the caller must leave it there rather than rerun.
    """
    place, final = st.empty(), None
    try:
        for name, data in store.client().job_events(job_id):
            if name != "job":
                continue
            final = data
            place.html(ui.stages(data, steps))
    except APIError as exc:
        st.error(str(exc))
        return None
    return final if final and final["status"] not in ui.ACTIVE else None


def start_indexing(source: str, force: bool = False, update: bool = False) -> bool:
    """Queue a repository. The form or dialog that is open then shows its progress."""
    source = clean_source(source)
    if not source:
        st.error("Enter a GitHub URL or a folder path.")
        return False
    try:
        accepted = store.client().ingest(source, force)
    except APIError as exc:
        st.error(exc.detail or str(exc))
        return False
    name = source.rstrip("/\\").replace("\\", "/").removesuffix(".git")
    if "github.com/" in name:
        name = name.split("github.com/", 1)[1]
    else:
        name = name.rpartition("/")[2] or name
    st.session_state["subjects"][accepted["job_id"]] = name
    st.session_state["indexing"] = {
        "job": accepted["job_id"],
        "source": source,
        "name": name,
        "update": update,
    }
    return True


def add_repository_form(key: str) -> None:
    """One form, used on the first-run page and in the dialog."""
    if "indexing" in st.session_state:
        _follow_indexing()
        return
    with st.form(key, border=False):
        source = st.text_input(
            "GitHub URL or folder path",
            placeholder="https://github.com/owner/repo",
            key=f"{key}_source",
        )
        force = st.checkbox(
            "Rebuild from scratch",
            key=f"{key}_force",
            help="Index every file again, not only the ones that changed. Use it if a "
            "repository shows as ready but questions find nothing.",
        )
        if st.form_submit_button("Add repository", type="primary") and start_indexing(
            source, force
        ):
            st.rerun(scope="fragment" if key == "dialog" else "app")


def _follow_indexing() -> None:
    running = st.session_state["indexing"]
    if not running["update"]:  # an update is named in the dialog's title
        ui.html(f'<p class="ca-lead">Indexing <b>{ui.esc(running["name"])}</b></p>')
    note = st.empty()
    note.caption("You can close this. The work carries on and is listed under Activity.")
    job = follow(running["job"], ui.INDEX_STAGES)
    note.empty()
    st.session_state.pop("indexing", None)

    if job and job["status"] == "succeeded":
        repo_id = job["result"]["repo_id"]
        if repo_id.startswith("local/"):
            # The API does not send a local repository's path back, so this
            # is the only way "Update" can work for a folder later on.
            st.session_state["folders"][repo_id] = str(Path(running["source"]))
        if running["update"]:
            store.notify(f"{short_name(repo_id)} is up to date")
            st.rerun()
        store.open_repository(repo_id)
        store.notify(f"{short_name(repo_id)} is ready")
        st.switch_page(store.ASK)
    if job:
        st.error(error_text(job.get("error")) or f"Indexing was {job['status']}.")
    if st.button("Try again", key="index_again"):
        st.rerun()


def _stop_watching() -> None:
    """Closing the dialog ends the watching, so it cannot change the page later."""
    st.session_state.pop("indexing", None)


def repository_dialog() -> None:
    """Add a repository, or watch the one that was just queued for an update.

    Call it after the rest of the page is drawn. It stays in this function
    for as long as the job runs, and what comes later would wait for it.
    """
    running = st.session_state.get("indexing")
    title = f"Updating {running['name']}" if running else "Add a repository"
    st.dialog(title, on_dismiss=_stop_watching)(lambda: add_repository_form("dialog"))()
