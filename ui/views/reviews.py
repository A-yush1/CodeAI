"""Reviews: five specialists read a pull request and report what they can prove."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import components as ui
import jobs
import store
import streamlit as st
from api_client import APIError
from formatting import (
    Finding,
    ago,
    duration,
    error_text,
    fix_prompt,
    job_subject,
    linkify,
    money,
    parse_report,
    plain,
    plural,
    source_link,
)

state = st.session_state

SEVERITIES = ("critical", "high", "medium", "low", "info")
FILTER_FROM = 4  # a shorter list is quicker to read than to filter
# What each specialist is told to look for, in the order they are listed.
REVIEWERS = (
    ("correctness", "Wrong results, unhandled empty values, errors that escape"),
    ("security", "Injection, leaked secrets, checks that can be bypassed"),
    ("performance", "Queries in loops, repeated work, whole files read into memory"),
    ("convention", "Breaks with the patterns already used in this codebase"),
    ("documentation", "Missing or outdated docstrings on public code"),
)


def request_form() -> None:
    with (
        st.container(key="review_box"),
        st.form("review_request", border=False),
        st.container(key="review_form", horizontal=True),
    ):
        reference = st.text_input(
            "Pull request",
            placeholder="owner/repo#123 or a GitHub pull request URL",
            label_visibility="collapsed",
        )
        publish = st.checkbox(
            "Post comments to GitHub",
            help="Needs a GitHub token or app on the server. Off, the review stays here.",
        )
        submitted = st.form_submit_button("Review", type="primary")
    if not submitted:
        return
    if not reference.strip():
        st.error("Enter a pull request, for example psf/requests#6731.")
        return
    try:
        accepted = store.client().review(reference.strip(), publish)
    except APIError as exc:
        st.error(exc.detail or str(exc))
        return
    name = reference.strip().removeprefix("https://github.com/").replace("/pull/", "#")
    state["subjects"][accepted["job_id"]] = name.rstrip("/")
    state["open_review"] = accepted["job_id"]


def history(reviews: list[dict[str, Any]], selected: str) -> None:
    with st.container(key="review_list", gap=None):
        for job in reviews:
            mark = "open" if job["id"] == selected else "item"
            with st.container(key=f"review_{mark}_{job['id']}", gap=None):
                if st.button(
                    plain(job_subject(job, state["subjects"])),
                    key=f"pick_{job['id']}",
                    type="tertiary",
                    width="stretch",
                ):
                    state["open_review"] = job["id"]
                    st.rerun()
                ui.html(
                    f'<div class="ca-under">{ui.dot(*ui.outcome(job))}'
                    f"<span>{ago(job['created_at'])}</span></div>"
                )


def reviewed_code(job: dict[str, Any]) -> dict[str, Any] | None:
    """The commit that was reviewed, in the shape `source_link` takes."""
    match = re.fullmatch(r"([\w.-]+/[\w.-]+)#\d+", job_subject(job, state["subjects"]))
    sha = (job.get("result") or {}).get("reviewed_sha")
    if not match or not sha:
        return None
    return {"source_url": f"https://github.com/{match[1]}", "commit_sha": sha}


def show_finding(finding: Finding, number: int, code: dict[str, Any] | None) -> None:
    level = finding.severity
    also = f"<span>also flagged by {ui.esc(finding.also)}</span>" if finding.also else ""
    link = source_link(code, finding.source) if finding.source else None
    place = ui.esc(finding.location)
    place = (
        f'<a class="ca-mark" href="{ui.esc(link)}" target="_blank" rel="noopener">{place}</a>'
        if link
        else f'<code class="ca-mark">{place}</code>'
    )
    ui.html(
        f'<div class="ca-finding"><span class="ca-sev ca-sev-{ui.esc(level)}">'
        f"{ui.esc(level.capitalize())}</span><h3>{ui.inline_code(finding.title)}</h3>"
        f"<p>{place}<span>{ui.esc(finding.category)}</span>{also}</p></div>"
    )
    if finding.body:
        st.markdown(linkify(finding.body, code))
    if finding.suggestion:
        with st.container(key=f"fix_{number}"):
            st.markdown(f"**Suggested fix**  \n{linkify(finding.suggestion, code)}")


def filtered(job_id: str, findings: list[Finding]) -> list[Finding]:
    """The findings to show. The verdict and the totals above never change with this."""
    if len(findings) < FILTER_FROM:
        return findings
    counts = Counter(finding.severity for finding in findings)
    chosen = st.pills(
        "Show only",
        [s for s in SEVERITIES if s in counts],
        selection_mode="multi",
        format_func=lambda s: f"{s.capitalize()} {counts[s]}",
        key=f"severity_{job_id}",
        label_visibility="collapsed",
    )
    if not chosen:
        return findings
    shown = [finding for finding in findings if finding.severity in chosen]
    st.caption(f"Showing {len(shown)} of {plural(len(findings), 'finding')}.")
    return shown


def reviewer_table(reviewers: list[dict[str, Any]]) -> str:
    rows = []
    for run in reviewers:
        if run.get("error"):
            result = ui.dot("bad", "Failed")
        elif run["kept"]:
            result = f"<b>{plural(run['kept'], 'finding')}</b>"
        else:
            result = "Nothing to report"
        dropped = run["raw"] - run["kept"]
        note = f"{dropped} more did not pass the checks" if dropped > 0 else ""
        rows.append(
            f"<div><span>{ui.esc(run['category'].capitalize())}</span><span>{result}</span>"
            f"<small>{'' if run.get('error') else note}</small></div>"
        )
    return f'<div class="ca-reviewers">{"".join(rows)}</div>'


def posting_note(result: dict[str, Any]) -> str:
    """Whether the comments reached GitHub. Empty if nobody asked for that."""
    if result.get("published"):
        inline = result.get("inline_comments") or 0
        if result.get("fell_back_to_body"):
            return "Posted to GitHub as one comment, because GitHub refused the comments on lines."
        return f"Posted to GitHub with {plural(inline, 'comment')} on the changed lines."
    if reason := result.get("skipped_reason"):
        return f"Not posted to GitHub: {reason}"
    return ""


def show_report(job: dict[str, Any]) -> None:
    result = job["result"] or {}
    if result.get("skipped"):
        ui.empty("This review was skipped", str(result.get("reason") or "").capitalize())
        return

    failed = [r for r in result["reviewers"] if r.get("error")]
    if failed:
        # The verdict only covers the reviewers that ran, and "clean" from
        # none of them would read as approval.
        st.warning(
            f"{len(failed)} of {len(result['reviewers'])} reviewers could not finish, so this "
            "is not a complete review. Check the model connection under Settings."
        )
    ui.html(
        ui.facts(
            [
                ("Findings", str(result["findings"])),
                ("Blocking", str(result["blocking"])),
                ("Files reviewed", str(result["files_reviewed"])),
                ("Time", duration(result["elapsed_ms"] / 1000)),
                ("Cost", money(result["cost_usd"])),
            ],
            across=True,
        )
    )
    if note := posting_note(result):
        st.caption(plain(note))

    code = reviewed_code(job)
    report = parse_report(result["report_markdown"], result["findings"])
    if report is None:
        st.markdown(linkify(result["report_markdown"], code))
    else:
        if report.summary and not failed:
            st.markdown(linkify(report.summary, code))
        for number, finding in enumerate(filtered(job["id"], report.findings)):
            show_finding(finding, number, code)
    ui.section("Reviewers", apart=True)
    ui.html(reviewer_table(result["reviewers"]))


def take_away(job: dict[str, Any]) -> None:
    """Ways to use the review somewhere else."""
    result = job.get("result") or {}
    markdown = result.get("report_markdown")
    if not markdown:
        return
    subject = job_subject(job, state["subjects"])
    report = parse_report(markdown, result["findings"])
    if report and report.findings:
        with st.popover("Copy as prompt", type="tertiary", icon=":material/content_copy:"):
            st.caption(
                "All findings as one request for a coding assistant. The text quotes the pull "
                "request, so read it before you use it."
            )
            st.code(
                fix_prompt(subject, report.findings), language=None, wrap_lines=True, height=300
            )
    st.download_button(
        "Download",
        markdown,
        file_name=f"review-{re.sub(r'[^A-Za-z0-9]+', '-', subject).strip('-')}.md",
        mime="text/markdown",
        on_click="ignore",
        type="tertiary",
        icon=":material/download:",
    )


def show_review(job: dict[str, Any]) -> None:
    with st.container(key="review_head", horizontal=True, vertical_alignment="center"):
        ui.html(
            f'<div class="ca-title"><h2>{ui.esc(job_subject(job, state["subjects"]))}</h2>'
            f"{ui.dot(*ui.outcome(job))}</div>"
        )
        take_away(job)
        if url := (job.get("result") or {}).get("review_url"):
            st.link_button("Open on GitHub", url)
    if job["status"] in ui.ACTIVE:
        st.caption("You can leave this page. The review carries on without it.")
        if jobs.follow(job["id"], ui.REVIEW_STAGES):
            st.rerun()
        # The stream broke off and its error is on screen. Rerunning by itself
        # would wipe that and try again at once, for ever.
        st.button("Check again")
    elif job["status"] == "succeeded":
        show_report(job)
    elif job["status"] == "failed":
        st.error(linkify(error_text(job.get("error")) or "The review failed.", None))
    else:
        ui.empty("This review was cancelled", "Start it again with the form above.")


ui.page_header("Reviews", "Five specialists read a pull request and report what they can prove.")
request_form()

try:
    reviews = store.client().jobs(kind="review", limit=30)
except APIError as exc:
    st.error(str(exc))
    st.stop()

if not reviews:
    with st.container(key="sheet_reviewers"):
        ui.section("Who reads it")
        rows = "".join(
            f"<div><span>{name.capitalize()}</span><span>{about}</span></div>"
            for name, about in REVIEWERS
        )
        ui.html(f'<div class="ca-reviewers ca-wide">{rows}</div>')
    st.stop()

wanted = state.get("open_review") or st.query_params.get("review")
chosen = next((job for job in reviews if job["id"] == wanted), reviews[0])
st.query_params["review"] = chosen["id"]  # so a link or a reload opens the same one
side, main = st.columns([2, 5], gap="medium")
with side:
    history(reviews, chosen["id"])
with main, st.container(key="review_detail"):
    show_review(chosen)
