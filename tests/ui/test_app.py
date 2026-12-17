"""The Streamlit UI, driven headlessly against a live API server.

Streamlit's AppTest runs the real script — every widget, every rerun — with
no browser. The API behind it is the real app on a real port, wired with
the same fakes as the rest of the suite, with its workers running, so an
ingest submitted through the UI's form is processed exactly as in
production and its progress arrives over the event stream.
"""

from __future__ import annotations

import html
import re
import socket
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import uvicorn

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from codeai.api import create_app  # noqa: E402
from codeai.llm.resilience import BudgetExceededError  # noqa: E402

from ..conftest import API_KEY  # noqa: E402, TID252

UI_DIR = Path(__file__).resolve().parents[2] / "ui"
sys.path.insert(0, str(UI_DIR))  # the app imports its sibling modules

from api_client import APIError, CodeAIClient  # noqa: E402

PAGES = ["ask", "repositories", "reviews", "activity", "settings"]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def live_api(container, monkeypatch) -> Iterator[str]:  # type: ignore[no-untyped-def]
    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(create_app(container), host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    url = f"http://127.0.0.1:{port}"
    monkeypatch.setenv("CODEAI_API_URL", url)
    monkeypatch.setenv("CODEAI_API_KEY", API_KEY)
    yield url
    server.should_exit = True
    thread.join(10)


@pytest.fixture
def indexed(live_api, sample_repo) -> str:  # type: ignore[no-untyped-def]
    """The sample repository, already in the index. Returns its id."""
    client = CodeAIClient(live_api, API_KEY)
    job_id = client.ingest(str(sample_repo))["job_id"]
    final = [data for name, data in client.job_events(job_id) if name == "job"][-1]
    assert final["status"] == "succeeded", final
    return final["result"]["repo_id"]


def _app() -> AppTest:
    return AppTest.from_file(str(UI_DIR / "app.py"), default_timeout=60)


def _button(at: AppTest, label: str):  # type: ignore[no-untyped-def]
    return next(b for b in at.button if b.label == label)


def _html(at: AppTest) -> str:
    """Everything the app drew with its own HTML."""
    return "\n".join(element.proto.body for element in at.get("html"))


def _questions(at: AppTest) -> list[str]:
    """The questions on screen, oldest first."""
    return [html.unescape(q) for q in re.findall(r'class="ca-question">(.*?)</h2>', _html(at))]


def test_add_the_first_repository_then_chat(live_api, sample_repo) -> None:  # type: ignore[no-untyped-def]
    at = _app().run()
    assert not at.exception
    assert "Add your first repository" in _html(at)

    # Quoted, as Windows' "Copy as path" gives it.
    at.text_input(key="first_source").input(f'"{sample_repo}"')
    _button(at, "Add repository").click().run()
    assert not at.exception, at.exception
    # Indexing finished, and the new repository is open and ready to ask about.
    assert any("is ready" in t.value for t in at.toast), [e.value for e in at.error]
    repo_id = at.session_state["repo"]
    assert at.selectbox(key="repo_picker").value == repo_id
    assert repo_id.startswith("local/sample")

    at.chat_input[0].set_value("how is tax applied?").run()
    assert not at.exception
    assert _questions(at) == ["how is tax applied?"]
    assert any("shop/" in m.value for m in at.markdown)
    assert "verified" in _html(at)
    assert 'class="ca-code"' in _html(at)  # the cited lines themselves

    # The session id was kept, so a follow-up continues the same conversation.
    session_id = at.session_state["thread"]["session"]
    at.chat_input[0].set_value("and discounts?").run()
    assert at.session_state["thread"]["session"] == session_id
    turns = CodeAIClient(live_api, API_KEY).session(session_id)["turns"]
    assert [t["question"] for t in turns] == ["how is tax applied?", "and discounts?"]

    # A reload starts a new browser session: the address bar brings the chat back.
    again = _app()
    again.query_params["repo"], again.query_params["chat"] = repo_id, session_id
    again.run()
    assert not again.exception
    assert _questions(again) == ["how is tax applied?", "and discounts?"]


def test_a_suggested_question_is_asked_in_one_click(indexed) -> None:  # type: ignore[no-untyped-def]
    at = _app().run()
    at.button(key="suggest_0").click().run()
    assert not at.exception
    (turn,) = at.session_state["thread"]["turns"]
    assert _questions(at) == [turn["question"]]
    assert turn["answer"]

    _button(at, "New chat").click().run()
    assert at.session_state["thread"] is None
    assert _questions(at) == []
    at.button(key="recent_item_0").click().run()  # and back, from the sidebar
    assert _questions(at) == [turn["question"]]


def test_a_question_is_shown_as_it_was_typed(indexed) -> None:  # type: ignore[no-untyped-def]
    """Neither Markdown, which would turn __init__ bold, nor HTML."""
    asked = "what does __init__ do with <b>*args*</b>?"
    at = _app().run()
    at.chat_input[0].set_value(asked).run()
    assert not at.exception
    assert _questions(at) == [asked]
    assert "<b>*args*" not in _html(at)


def test_a_stopped_question_is_kept_and_can_be_asked_again(indexed) -> None:  # type: ignore[no-untyped-def]
    at = _app().run()
    at.chat_input[0].set_value("how is tax applied?").run()
    (turn,) = at.session_state["thread"]["turns"]
    turn.update(answer="", ok=False, stopped=True)  # what pressing Stop leaves behind
    at.run()
    assert "Stopped before the answer arrived" in _html(at)
    _button(at, "Ask again").click().run()
    (turn,) = at.session_state["thread"]["turns"]
    assert turn["ok"] and turn["question"] == "how is tax applied?"


def test_quick_find_opens_what_it_lists(indexed) -> None:  # type: ignore[no-untyped-def]
    at = _app().run()
    at.button(key="find").click().run()
    assert not at.exception
    finder = at.selectbox(key="finder_choice")
    assert {"Ask", "Repositories", "Reviews", "Activity", "Settings"} < set(finder.options)
    assert "Ask about sample" in finder.options
    finder.select("Activity").run()
    assert not at.exception
    assert "<h1>Activity</h1>" in _html(at)


def test_activity_can_be_narrowed_to_one_kind(indexed) -> None:  # type: ignore[no-untyped-def]
    at = _app().run()
    at.switch_page("views/activity.py").run()
    assert "ca-job" in _html(at)
    at.segmented_control(key="activity_kind").set_value("Reviews").run()
    assert not at.exception
    assert "No finished jobs of this kind." in [c.value for c in at.caption]


def test_a_repository_that_is_being_updated_stays_open(indexed, container) -> None:  # type: ignore[no-untyped-def]
    """Moving to another repository would send the next question to the wrong code."""
    at = _app().run()
    container.catalog.begin_ingest(repo_id=indexed, source_url=None, kind="local", local_path="/x")
    at.run()
    assert not at.exception
    assert at.session_state["repo"] == indexed
    assert "is being indexed" in at.info[0].value
    assert not at.chat_input


@pytest.mark.parametrize("page", PAGES)
def test_every_page_draws(page, indexed) -> None:  # type: ignore[no-untyped-def]
    at = _app().run()
    at.switch_page(f"views/{page}.py").run()
    assert not at.exception
    assert not at.error
    assert len(_html(at)) > 200


@pytest.mark.parametrize("page", PAGES)
def test_every_page_draws_before_anything_is_indexed(page, live_api) -> None:  # type: ignore[no-untyped-def]
    at = _app().run()
    at.switch_page(f"views/{page}.py").run()
    assert not at.exception
    assert not at.error


def test_a_refused_question_says_why_and_can_be_asked_again(  # type: ignore[no-untyped-def]
    indexed, container, monkeypatch
) -> None:
    """The server refuses before the stream opens, with a real 402."""

    def refuse(session_id: str, estimate: float = 0.0) -> None:
        raise BudgetExceededError(f"session {session_id} is spent")

    at = _app().run()
    with monkeypatch.context() as patch:
        patch.setattr(container.costs, "check_budget", refuse)
        at.chat_input[0].set_value("how is tax applied?").run()
    assert not at.exception
    assert "used its budget" in at.error[0].value

    # That chat would refuse again, so the way on is the same question in a new one.
    refused = at.session_state["thread"]
    _button(at, "Ask in a new chat").click().run()
    assert not at.exception
    assert not at.error
    assert refused["turns"] == []  # moved, not repeated
    (turn,) = at.session_state["thread"]["turns"]
    assert turn["question"] == "how is tax applied?"
    assert turn["ok"]


def test_an_unreachable_api_is_reported_not_crashed(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("CODEAI_API_URL", f"http://127.0.0.1:{_free_port()}")
    at = _app().run()
    assert not at.exception
    assert "Cannot reach the API" in at.error[0].value
    # Settings stays open, because that is where a wrong URL is put right.
    at.switch_page("views/settings.py").run()
    assert not at.exception
    assert at.text_input[0].label == "API URL"


@pytest.mark.parametrize("url", ["http://127.0.0.1:1", "nonsense", ""])
def test_a_wrong_address_is_refused_and_the_working_one_kept(url, live_api) -> None:  # type: ignore[no-untyped-def]
    at = _app().run()
    at.switch_page("views/settings.py").run()
    at.text_input[0].set_value(url)
    _button(at, "Save").click().run()
    assert not at.exception
    assert "Nothing was changed" in at.error[0].value
    assert at.session_state["api_url"] == live_api


def test_the_saved_key_is_never_sent_to_the_page(live_api) -> None:  # type: ignore[no-untyped-def]
    at = _app().run()
    at.switch_page("views/settings.py").run()
    assert at.text_input[1].label == "API key"
    assert not at.text_input[1].value
    _button(at, "Save").click().run()  # left empty, so the key in use stays
    assert not at.error
    assert at.session_state["api_key"] == API_KEY


def test_a_bad_api_key_shows_the_servers_problem_details(live_api, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("CODEAI_API_KEY", "wrong")
    at = _app().run()
    assert "Unauthorized" in at.error[0].value


def test_an_error_on_a_stream_keeps_its_type(live_api) -> None:  # type: ignore[no-untyped-def]
    """A frozen APIError became a TypeError on its way out of the stream."""
    with pytest.raises(APIError) as caught:
        list(CodeAIClient(live_api, API_KEY).job_events("no-such-job"))
    assert caught.value.status == 404
