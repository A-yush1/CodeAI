"""Ask: questions about one repository, answered with the code that proves it."""

from __future__ import annotations

from typing import Any

import components as ui
import jobs
import store
import streamlit as st
from api_client import APIError
from formatting import (
    STEP_LABELS,
    duration,
    error_text,
    excerpt_from_preview,
    extract_sources,
    follow_ups,
    linkify,
    money,
    plural,
    repository_names,
    short_name,
    step_detail,
)

SUGGESTIONS = (
    "Where does execution start?",
    "How are errors handled and reported?",
    "Which classes hold the main data?",
    "What talks to the network or the disk?",
)

# What a refused question means to the person who asked it.
OVER_BUDGET = 402
REFUSALS = {
    OVER_BUDGET: "This chat has used its budget.",
    429: "Too many questions in a short time. Wait a few seconds, then ask again.",
}

# Brings a question that was just asked to the top of the page, so its answer
# is read from the start. Fixed text: nothing from outside is put into it.
SHOW_NEWEST = """<script>
requestAnimationFrame(() => {
  const asked = document.querySelectorAll(".ca-question");
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  asked[asked.length - 1]?.scrollIntoView({block: "start", behavior: calm ? "auto" : "smooth"});
});
</script>"""

state = st.session_state


def pick(question: str) -> None:
    """Ask this on the next run. For buttons, which run it before the page is drawn."""
    state["picked"] = question


def submit() -> None:
    pick(state["question"])


def stop(turn: dict[str, Any]) -> None:
    turn["stopped"] = True


def ask_again(thread: dict[str, Any], turn: dict[str, Any], elsewhere: bool = False) -> None:
    """Replace a failed turn with a new try, in this chat or in a fresh one."""
    thread["turns"] = [t for t in thread["turns"] if t is not turn]
    if elsewhere:
        store.open_thread(None)
    pick(turn["question"])


# ---------------------------------------------------------------- one turn


def step_lines(steps: list[dict[str, Any]]) -> str:
    rows = []
    for step in steps:
        label = STEP_LABELS.get(step["name"], ("", step["name"]))[1]
        detail = f"<code>{ui.esc(step['detail'][:160])}</code>" if step["detail"] else ""
        rows.append(f"<li>{ui.esc(label)} {detail}</li>")
    return f'<ul class="ca-steps">{"".join(rows)}</ul>'


def check_detail(data: dict[str, Any]) -> str:
    """What the server's citation check found, in words."""
    wrong = data.get("invalid") or []
    if not wrong:
        return f"all {data['valid']} match the indexed code" if data.get("valid") else "none given"
    found = f"{', '.join(wrong[:3])} did not match the indexed code"
    return found + (", so the answer was written again" if data.get("retrying") else "")


def verdict_line(turn: dict[str, Any]) -> str:
    """How far the answer can be trusted, then what it took."""
    valid, invalid = turn.get("citations_valid"), turn.get("citations_invalid", 0)
    parts = []
    if valid is None:
        parts.append(ui.dot("idle", "Restored from history"))
    elif valid and not invalid:
        parts.append(ui.dot("ok", f"{plural(valid, 'citation')} verified"))
    elif valid or invalid:
        parts.append(ui.dot("warn", f"{valid} of {plural(valid + invalid, 'citation')} verified"))
    else:
        parts.append(ui.dot("warn", "No citations"))
    if "elapsed_ms" in turn:
        parts.append(f"<span>{duration(turn['elapsed_ms'] / 1000)}</span>")
    if turn.get("cost_usd"):
        parts.append(f"<span>{money(turn['cost_usd'])}</span>")
    return f'<div class="ca-verdict">{"".join(parts)}</div>'


def show_failure(turn: dict[str, Any], index: int) -> None:
    if turn["answer"]:
        st.error(linkify(turn["answer"], None))
    else:
        ui.html('<p class="ca-stopped">Stopped before the answer arrived.</p>')
    # A chat that has spent its budget refuses every question from then on.
    spent = turn.get("refused") == OVER_BUDGET
    st.button(
        "Ask in a new chat" if spent else "Ask again",
        key=f"again_{index}",
        on_click=ask_again,
        args=(store.current_thread(), turn, spent),
    )


def show_answer(turn: dict[str, Any], repo: dict[str, Any], index: int) -> None:
    st.markdown(linkify(turn["answer"], repo))
    sources = extract_sources(turn["answer"])
    if sources:
        ui.html(ui.evidence(sources, turn.get("excerpts", []), repo))
    elif turn.get("citations_valid") == 0:
        with st.container(key=f"no_match_{index}", horizontal=True, vertical_alignment="center"):
            st.caption(
                "Nothing in the index supported an answer. If the API was restarted since this "
                "repository was added, its index may be empty."
            )
            if st.button("Check repositories", key=f"check_{index}"):
                st.switch_page(store.REPOSITORIES)
    with st.container(key=f"foot_{index}", horizontal=True, vertical_alignment="center"):
        ui.html(verdict_line(turn))
        with st.popover(
            "Copy", type="tertiary", icon=":material/content_copy:", key=f"copy_{index}"
        ):
            st.caption("Markdown, with links to the cited lines.")
            st.code(linkify(turn["answer"], repo), language="markdown", wrap_lines=True, height=260)


def show_turn(turn: dict[str, Any], repo: dict[str, Any], index: int, newest: bool) -> None:
    with st.container(key=f"turn_{index}"):
        ui.question(turn["question"])
        if steps := turn.get("steps"):
            with st.expander(plural(len(steps), "step"), type="compact", key=f"steps_{index}"):
                ui.html(step_lines(steps))
        if not turn["ok"]:
            show_failure(turn, index)
            return
        show_answer(turn, repo, index)
        # Without a model, the server answers everything by quoting a search
        # result, so "What calls this?" would get a confident wrong reply.
        if newest and (ideas := follow_ups(turn)) and not store.offline_mode():
            with st.container(key=f"next_{index}", horizontal=True):
                for n, idea in enumerate(ideas):
                    asked = idea.replace("`", "")
                    st.button(idea, key=f"idea_{index}_{n}", on_click=pick, args=(asked,))


# ---------------------------------------------------------------- asking


def ask(question: str, repo: dict[str, Any]) -> None:
    """Stream one answer, then store it. The page reruns to draw it for good."""
    thread = store.current_thread() or store.new_thread(repo["repo_id"])
    turn: dict[str, Any] = {"question": question, "answer": "", "ok": False, "steps": []}
    # Kept from the start, so a question that is stopped halfway is not lost.
    thread["turns"].append(turn)
    with st.container(key=f"turn_{len(thread['turns']) - 1}"):
        ui.question(question)
        st.html(SHOW_NEWEST, unsafe_allow_javascript=True)
        progress = st.status("Reading the question", type="compact", expanded=True)
        # An ordinary button, because a click on one starts a new run at once
        # even while this one is waiting for the server.
        st.button("Stop", key="stop", icon=":material/stop_circle:", on_click=stop, args=(turn,))
        stream(question, repo, thread, turn, progress)
    if turn.get("stopped"):
        st.stop()
    if thread["session"]:
        try:
            saved = store.client().session(thread["session"])
            thread["spend"] = (saved["spent_usd"], saved["budget_usd"])
        except APIError:
            pass  # the budget meter is a courtesy; the answer is what matters


def stream(
    question: str, repo: dict[str, Any], thread: dict[str, Any], turn: dict[str, Any], progress: Any
) -> None:
    excerpts = turn["excerpts"] = []
    log = progress.empty()  # `with progress:` would mark it finished on the way out

    def say(label: str) -> None:
        progress.update(label=label, expanded=True)  # left out, it would fold up

    def record(name: str, detail: str) -> None:
        turn["steps"].append({"name": name, "detail": detail})
        say(STEP_LABELS.get(name, (name, ""))[0])
        log.html(step_lines(turn["steps"]))

    try:
        for name, data in store.client().chat_stream(repo["repo_id"], question, thread["session"]):
            if turn.get("stopped"):
                return
            if name == "session":
                thread["session"] = data["session_id"]
            elif name == "tool_call":
                record(data["name"], step_detail(data["arguments"]))
            elif name == "tool_result":
                if excerpt := excerpt_from_preview(data["preview"], data["chars"]):
                    excerpts.append(excerpt)
                say("Writing an answer")
            elif name == "verification":
                record("verify", check_detail(data))
            elif name == "answer":
                keep = ("citations_valid", "citations_invalid", "cost_usd", "elapsed_ms")
                turn |= {key: data[key] for key in keep}
                turn["ok"] = bool(data["answer"])
                turn["answer"] = data["answer"] or data.get("error") or "No answer came back."
            elif name == "error":
                turn["answer"] = data["message"]
    except APIError as exc:
        turn["answer"] = REFUSALS.get(exc.status) or exc.detail or exc.title
        turn["refused"] = exc.status
    if not turn["answer"]:
        turn["answer"] = "The connection closed before an answer arrived."


# ---------------------------------------------------------------- page parts


def transcript(thread: dict[str, Any], repo: dict[str, Any]) -> str:
    parts = [f"# {repo['repo_id']}\n"]
    for turn in thread["turns"]:
        parts.append(f"## {turn['question']}\n\n{linkify(turn['answer'], repo)}\n")
    return "\n".join(parts)


def toolbar(repo: dict[str, Any], thread: dict[str, Any] | None) -> None:
    choices = store.ready_repositories() | {repo["repo_id"]: repo}
    names = repository_names(choices.values())

    def changed() -> None:
        store.open_repository(state["repo_picker"])

    with st.container(key="toolbar", horizontal=True, vertical_alignment="center"):
        state["repo_picker"] = repo["repo_id"]
        st.selectbox(
            "Repository",
            list(choices),
            key="repo_picker",
            format_func=names.__getitem__,
            on_change=changed,
            label_visibility="collapsed",
            icon=":material/folder_open:",
            width=300,
        )
        st.space("stretch")
        if thread and thread["turns"]:
            st.download_button(
                "Export",
                transcript(thread, repo),
                file_name="codeai-chat.md",
                mime="text/markdown",
                on_click="ignore",
                type="tertiary",
                icon=":material/download:",
                help="Download this chat as Markdown",
            )
            if st.button("New chat", icon=":material/add:", shortcut="N"):
                store.open_thread(None)
                st.rerun()


def repository_panel(repo: dict[str, Any], thread: dict[str, Any] | None) -> None:
    commit = repo.get("commit_sha")
    base = (repo.get("source_url") or "").removesuffix(".git")
    rows = [
        ("Files", f"{repo['file_count']:,}"),
        ("Symbols", f"{repo['symbol_count']:,}"),
        ("Call links", f"{repo['edge_count']:,}"),
        ("Indexed chunks", f"{repo['chunk_count']:,}"),
    ]
    if commit:
        sha = f"<code>{ui.esc(commit[:7])}</code>"
        rows.append(
            (
                "Commit",
                f'<a href="{ui.esc(base)}/commit/{ui.esc(commit)}" target="_blank" '
                f'rel="noopener">{sha}</a>'
                if base.startswith("https://")
                else sha,
            )
        )
    else:
        rows.append(("Source", "Local folder"))
    more = ""
    if thread and thread["spend"] and thread["spend"][1]:
        spent, budget = thread["spend"]
        more = ui.meter("Chat budget", f"{money(spent)} of {money(budget)}", spent / budget)
    if store.offline_mode():
        more += (
            '<p class="ca-note">The server has no language model connected. Answers quote the '
            "closest match in the code.</p>"
        )
    ui.html(f'<div class="ca-panel"><h2>In this index</h2>{ui.facts(rows)}{more}</div>')


def start_heading(repo: dict[str, Any]) -> None:
    ui.html(
        f'<div class="ca-start">{ui.CLAY_MARK}'
        f"<h1>Ask about {ui.esc(short_name(repo['repo_id']))}</h1>"
        "<p>Every answer names the file and lines it rests on, and each of those references is "
        "checked against the indexed code before you see it.</p></div>"
    )


def suggestions() -> None:
    with st.container(key="suggestions"):
        for index, suggestion in enumerate(SUGGESTIONS):
            st.button(
                suggestion,
                key=f"suggest_{index}",
                width="stretch",
                icon=":material/arrow_forward:",
                icon_position="right",
                on_click=pick,
                args=(suggestion,),
            )


def composer(repo: dict[str, Any], follow_up: bool) -> None:
    with st.container(key="composer"):
        st.chat_input(
            "Ask a follow-up" if follow_up else f"Ask about {short_name(repo['repo_id'])}",
            key="question",
            max_chars=4000,
            submit_mode="disable",
            on_submit=submit,
        )


def unavailable(repo: dict[str, Any]) -> None:
    """The chosen repository cannot be asked about now. Say why, and keep it chosen."""
    name = short_name(repo["repo_id"])
    if repo["status"] == "failed":
        st.error(f"{name} could not be indexed. {error_text(repo.get('last_error'))}")
        if st.button("Open Repositories"):
            st.switch_page(store.REPOSITORIES)
        return
    st.info(f"{name} is being indexed. You can ask about it as soon as that is done.")

    @st.fragment(run_every=3)
    def wait() -> None:
        try:
            fresh = store.client().repository(repo["repo_id"])
        except APIError:
            return
        if fresh["status"] in ("ready", "failed"):
            st.rerun()

    wait()


def first_run() -> None:
    """No repository is ready. Why that is decides what to say."""
    others = state["repos"]
    busy = [r for r in others if r["status"] not in ("ready", "failed")]
    with st.container(key="first_run"):
        ui.html(
            f'<div class="ca-start">{ui.CLAY_MARK}'
            f"<h1>{'Add a repository to ask about' if others else 'Add your first repository'}</h1>"
            "<p>CodeAI reads the Python files, splits them into functions and classes, and maps "
            "which code calls which. After that you can ask about any of it.</p></div>"
        )
        if busy and "indexing" not in state:
            unavailable(busy[0])
        elif others and "indexing" not in state:
            st.warning("None of your repositories could be indexed. Repositories shows why.")
        with st.container(key="sheet_first"):
            jobs.add_repository_form("first")


# ---------------------------------------------------------------- the page

repo = store.current_repository()
if repo is None:
    first_run()
    st.stop()

store.restore_thread(repo["repo_id"])
thread = store.current_thread()
ready = repo["status"] == "ready"
question = state.pop("picked", None) if ready else None

conversation, aside = st.columns([5, 2], gap="large")

with aside, st.container(key="aside"):
    repository_panel(repo, thread)

with conversation, st.container(key="ask"):
    toolbar(repo, thread)
    if not ready:
        unavailable(repo)
    if not thread and not question:
        if ready:
            start_heading(repo)
            composer(repo, follow_up=False)
            suggestions()
    else:
        turns = thread["turns"] if thread else []
        with st.container(key="conversation"):
            if thread and thread.get("restored"):
                st.caption("Picked up from where you left off. Only the latest questions are kept.")
            for index, turn in enumerate(turns):
                show_turn(turn, repo, index, index == len(turns) - 1 and not question)
            live = st.container(key="live")
        if ready:
            composer(repo, follow_up=True)
        if question:
            with live:
                ask(question, repo)
            st.rerun()

# The address bar always names what is on screen, so a reload comes back to it.
st.query_params["repo"] = repo["repo_id"]
if thread and thread["session"]:
    st.query_params["chat"] = thread["session"]
elif "chat" in st.query_params:
    del st.query_params["chat"]
