"""Activity: everything the server is doing, and what it did before."""

from __future__ import annotations

from typing import Any

import components as ui
import store
import streamlit as st
from api_client import APIError
from formatting import ago, duration, error_text, job_subject, parse_time, plural

REFRESH_SECONDS = 2
PAGE = 20
MOST = 200  # the most the API returns at once
KINDS = {"ingest": "Indexing", "review": "Review"}

state = st.session_state


def took(job: dict[str, Any]) -> str:
    start, end = parse_time(job["started_at"]), parse_time(job["finished_at"])
    return duration((end - start).total_seconds()) if start and end else "–"


def summary(job: dict[str, Any]) -> str:
    result = job.get("result") or {}
    if job["status"] == "failed":
        return error_text(job.get("error")) or "No error was recorded"
    if result.get("skipped"):
        return str(result.get("reason") or "Nothing had changed")
    if job["kind"] == "review" and "findings" in result:
        failed = sum(bool(run.get("error")) for run in result.get("reviewers", []))
        if failed:
            return f"{failed} of {len(result['reviewers'])} reviewers failed"
        return plural(result["findings"], "finding")
    if "files_total" in result:
        changed = result["files_changed"]
        return f"{plural(result['files_total'], 'file')}, " + (
            f"{changed:,} indexed" if changed else "none changed"
        )
    return ""


def details(job: dict[str, Any]) -> str:
    """What opens under a row. Empty if there is nothing more to say."""
    result = job.get("result") or {}
    if job["status"] == "failed":
        tries = f"Gave up after {plural(job['attempts'], 'attempt')}."
        return f'<p class="ca-note">{tries}</p><pre>{ui.esc(job.get("error") or "")}</pre>'
    # An update that found nothing new did no work, so its counts are all zero.
    if "chunks_total" not in result or result.get("skipped"):
        return ""
    rows = [
        ("Chunks indexed", f"{result['chunks_embedded']:,} of {result['chunks_total']:,}"),
        ("Symbols", f"{result['symbols']:,}"),
        ("Call links", f"{result['edges']:,}"),
        ("Secrets removed", f"{result['secrets_redacted']:,}"),
        ("Files skipped", f"{result['files_failed']:,}"),
    ]
    times = ui.stage_times(result["stage_seconds"]) if result.get("stage_seconds") else ""
    return f'<div class="ca-split">{ui.facts(rows)}{times}</div>'


def name_cell(job: dict[str, Any]) -> str:
    return (
        f'<span class="ca-name"><b>{ui.esc(job_subject(job, state["subjects"]))}</b>'
        f"<small>{ui.esc(KINDS.get(job['kind'], job['kind']))}</small></span>"
    )


def row(job: dict[str, Any]) -> str:
    line = (
        f"{name_cell(job)}<span>{ui.dot(*ui.outcome(job))}</span>"
        f'<span class="ca-cut">{ui.esc(summary(job))}</span>'
        f'<span class="ca-num">{took(job)}</span>'
        f'<span class="ca-num">{ago(job["created_at"])}</span>'
    )
    if more := details(job):
        return (
            f'<details class="ca-job"><summary class="ca-row ca-jobs">{line}</summary>'
            f"<div>{more}</div></details>"
        )
    return f'<div class="ca-row ca-jobs">{line}</div>'


def cancel(job_id: str) -> None:
    """Ask for a stop. A running job only notices between two of its steps."""
    try:
        store.client().cancel_job(job_id)
    except APIError as exc:
        store.notify(str(exc))
    else:
        state["cancelling"].add(job_id)


def running(jobs: list[dict[str, Any]]) -> None:
    ui.section("In progress")
    for job in jobs:
        stages = ui.INDEX_STAGES if job["kind"] == "ingest" else ui.REVIEW_STAGES
        stopping = job["id"] in state["cancelling"]
        with st.container(key=f"active_{job['id']}", gap="small"):
            with st.container(horizontal=True, vertical_alignment="center"):
                ui.html(name_cell(job))
                st.button(
                    "Cancelling" if stopping else "Cancel",
                    key=f"cancel_{job['id']}",
                    disabled=stopping,
                    on_click=cancel,
                    args=(job["id"],),
                )
            ui.html(ui.stages(job, stages))
            if stopping:
                st.caption("It stops after the current step.")


def finished_table(jobs: list[dict[str, Any]]) -> None:
    heads = (
        "<span>Job</span><span>Status</span><span>Result</span>"
        '<span class="ca-num">Took</span><span class="ca-num">Started</span>'
    )
    with st.container(key="job_table", gap=None):
        ui.html(f'<div class="ca-row ca-jobs ca-th">{heads}</div>')
        for job in jobs:
            with st.container(
                key=f"job_row_{job['id']}", horizontal=True, vertical_alignment="top", wrap=False
            ):
                ui.html(row(job))
                with st.container(
                    key=f"job_actions_{job['id']}",
                    horizontal=True,
                    vertical_alignment="center",
                    width=76,
                ):
                    report = (job.get("result") or {}).get("report_markdown")
                    if report and st.button("Open", key=f"open_{job['id']}"):
                        state["open_review"] = job["id"]
                        st.switch_page(store.REVIEWS)


def listing() -> None:
    limit = state.setdefault("activity_limit", PAGE)
    kind = {"Indexing": "ingest", "Reviews": "review"}.get(state.get("activity_kind") or "")
    try:
        # Running jobs are asked for on their own, so that a filter or a long
        # history never hides work that is still going on.
        active = [job for s in ui.ACTIVE for job in store.client().jobs(status=s)]
        recent = store.client().jobs(kind=kind, limit=min(limit + len(active) + 1, MOST))
    except APIError as exc:
        st.error(str(exc))
        return
    if state.get("activity_live", False) != bool(active):
        # The fragment's timer is fixed when the page runs, so starting or
        # stopping it takes a full run.
        state["activity_live"] = bool(active)
        st.rerun()
    finished = [job for job in recent if job["status"] not in ui.ACTIVE]
    if not active and not finished and kind is None:
        with st.container(key="sheet_empty"):
            ui.empty("Nothing has run yet", "Indexing and reviews are listed here as they run.")
        return
    if active:
        running(sorted(active, key=lambda job: job["created_at"], reverse=True))
    with st.container(
        key="filters",
        horizontal=True,
        vertical_alignment="center",
        horizontal_alignment="distribute",
    ):
        ui.section("Finished")
        st.segmented_control(
            "Show",
            ["All", "Indexing", "Reviews"],
            default="All",
            required=True,
            key="activity_kind",
            label_visibility="collapsed",
        )
    if finished:
        finished_table(finished[:limit])
    else:
        st.caption("No finished jobs of this kind.")
    if len(finished) > limit and limit < MOST:
        st.button(
            "Show older", on_click=lambda: state.update(activity_limit=min(limit + PAGE, MOST))
        )


ui.page_header("Activity", "Indexing and review jobs, newest first.")
st.fragment(listing, run_every=REFRESH_SECONDS if state.get("activity_live") else None)()
