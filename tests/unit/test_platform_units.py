"""Resilience, rate limiting, webhook security, GitHub auth, and the publisher."""

from __future__ import annotations

import threading
import time

import jwt
import pytest

from codeai.api.ratelimit import RateLimiter
from codeai.github.auth import GitHubAppAuth, TokenAuth
from codeai.github.client import GitHubValidationError
from codeai.github.publisher import ReviewPublisher, review_marker
from codeai.github.webhooks import PullRequestEvent, sign, verify_signature
from codeai.llm.resilience import (
    CircuitBreaker,
    CircuitState,
    LLMUnavailableError,
    RetryPolicy,
)
from codeai.review.models import Finding, ReviewCategory, ReviewReport, Severity

# ---------- circuit breaker ----------


def _open_breaker(recovery: float = 0.05) -> CircuitBreaker:
    breaker = CircuitBreaker(failure_threshold=2, recovery_seconds=recovery)
    breaker.record_failure()
    breaker.record_failure()
    return breaker


def test_breaker_opens_after_the_threshold_and_rejects_fast() -> None:
    breaker = _open_breaker(recovery=60)
    assert breaker.state is CircuitState.OPEN
    with pytest.raises(LLMUnavailableError):
        breaker.before_call()


def test_breaker_recovers_through_one_successful_probe() -> None:
    breaker = _open_breaker()
    time.sleep(0.06)
    breaker.before_call()
    assert breaker.state is CircuitState.HALF_OPEN
    breaker.record_success()
    assert breaker.state is CircuitState.CLOSED


def test_a_failed_probe_reopens_immediately() -> None:
    breaker = _open_breaker()
    time.sleep(0.06)
    breaker.before_call()
    breaker.record_failure()
    assert breaker.state is CircuitState.OPEN


@pytest.mark.concurrency
def test_half_open_lets_exactly_one_concurrent_probe_through() -> None:
    """Before the lock, 20 of 20 simultaneous callers passed."""
    for _ in range(20):
        breaker = _open_breaker(recovery=0.01)
        time.sleep(0.02)
        passed: list[int] = []
        barrier = threading.Barrier(20)

        def call(
            i: int,
            b: CircuitBreaker = breaker,
            gate: threading.Barrier = barrier,
            out: list[int] = passed,
        ) -> None:
            gate.wait()
            try:
                b.before_call()
                out.append(i)
            except LLMUnavailableError:
                pass

        threads = [threading.Thread(target=call, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(passed) == 1


def test_retry_delays_grow_and_stay_capped() -> None:
    policy = RetryPolicy(base_delay=0.5, max_delay=4.0, jitter=False)
    assert [policy.delay_for(n) for n in (1, 2, 3, 4, 5)] == [0.5, 1.0, 2.0, 4.0, 4.0]
    jittered = RetryPolicy(base_delay=0.5, max_delay=4.0, jitter=True)
    assert all(0 <= jittered.delay_for(3) <= 2.0 for _ in range(50))


# ---------- token bucket ----------


def test_bucket_allows_a_burst_then_refuses_with_an_exact_wait() -> None:
    now = [0.0]
    limiter = RateLimiter(rate_per_minute=60, burst=3, clock=lambda: now[0])
    assert [limiter.check("a").allowed for _ in range(4)] == [True, True, True, False]
    assert limiter.check("a").retry_after_seconds == 1  # 60/min = one token a second
    now[0] += 1.0
    assert limiter.check("a").allowed


def test_buckets_are_per_client() -> None:
    limiter = RateLimiter(rate_per_minute=60, burst=1, clock=lambda: 0.0)
    assert limiter.check("a").allowed
    assert not limiter.check("a").allowed
    assert limiter.check("b").allowed


def test_the_client_table_is_bounded() -> None:
    limiter = RateLimiter(rate_per_minute=60, burst=1, max_clients=100, clock=lambda: 0.0)
    for i in range(1_000):
        limiter.check(f"ip-{i}")
    assert len(limiter._buckets) == 100


# ---------- webhook signatures ----------


BODY = b'{"action":"opened"}'


def test_only_the_right_secret_verifies() -> None:
    assert verify_signature("s3cret", BODY, sign("s3cret", BODY))
    assert not verify_signature("s3cret", BODY, sign("guess", BODY))


def test_any_change_to_the_body_breaks_the_signature() -> None:
    assert not verify_signature("s3cret", BODY + b" ", sign("s3cret", BODY))


@pytest.mark.parametrize("header", [None, "", "sha1=abc", "sha256="])
def test_missing_or_malformed_signatures_fail(header: str | None) -> None:
    assert not verify_signature("s3cret", BODY, header)


def test_no_configured_secret_fails_closed() -> None:
    assert not verify_signature("", BODY, sign("", BODY))


def _event(**pr: object) -> PullRequestEvent:
    payload = {
        "action": "opened",
        "pull_request": {
            "number": 7,
            "state": "open",
            "draft": False,
            "head": {"sha": "a" * 40, "repo": {"full_name": "fork/calc"}},
            **pr,
        },
        "repository": {"full_name": "acme/calc"},
        "installation": {"id": 99},
    }
    return PullRequestEvent.from_payload(payload)


def test_pull_request_events_parse() -> None:
    event = _event()
    assert (event.repo, event.number, event.installation_id) == ("acme/calc", 7, 99)
    assert event.is_from_fork
    assert event.dedupe_key == f"review:acme/calc#7@{'a' * 40}"
    assert event.should_review() == (True, "reviewable")


@pytest.mark.parametrize(
    ("change", "reason"),
    [({"draft": True}, "draft"), ({"state": "closed"}, "closed")],
)
def test_unreviewable_events_say_why(change: dict[str, object], reason: str) -> None:
    ok, why = _event(**change).should_review()
    assert not ok and reason in why


# ---------- GitHub App auth ----------


@pytest.fixture(scope="module")
def rsa_key() -> tuple[str, str]:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    public = (
        key.public_key()
        .public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
        .decode()
    )
    return private, public


def test_app_jwt_is_signed_backdated_and_short_lived(rsa_key: tuple[str, str]) -> None:
    private, public = rsa_key
    token = GitHubAppAuth(app_id="4242", private_key=private).app_jwt(now=1_000_000)
    claims = jwt.decode(
        token, public, algorithms=["RS256"], options={"verify_exp": False, "verify_iat": False}
    )
    assert claims["iss"] == "4242"
    assert claims["iat"] == 1_000_000 - 60  # clock-skew allowance
    assert claims["exp"] - 1_000_000 <= 600  # under GitHub's ten-minute ceiling


def test_installation_tokens_are_cached_until_near_expiry(rsa_key: tuple[str, str]) -> None:
    auth = GitHubAppAuth(app_id="1", private_key=rsa_key[0])
    minted: list[int] = []

    def fake_exchange(installation_id: int) -> tuple[str, float]:
        minted.append(installation_id)
        return f"tok-{len(minted)}", time.time() + 3_600

    auth._exchange = fake_exchange  # type: ignore[method-assign]
    assert auth.installation_token(9) == auth.installation_token(9) == "tok-1"
    assert minted == [9]


def test_a_token_about_to_expire_is_refreshed(rsa_key: tuple[str, str]) -> None:
    auth = GitHubAppAuth(app_id="1", private_key=rsa_key[0])
    tokens = iter([("old", time.time() + 60), ("new", time.time() + 3_600)])
    auth._exchange = lambda _id: next(tokens)  # type: ignore[method-assign]
    assert auth.installation_token(9) == "old"
    assert auth.installation_token(9) == "new"  # 60s left is inside the 5-minute margin


def test_token_auth_is_anonymous_without_a_token() -> None:
    assert TokenAuth(None).authorization(None) is None
    assert TokenAuth("t").authorization(None) == "Bearer t"


# ---------- publisher ----------


class FakeGitHub:
    """Records calls; can be told to reject inline comments like GitHub does."""

    def __init__(self, *, reject_inline: bool = False) -> None:
        self.reviews: list[dict[str, object]] = []
        self.reject_inline = reject_inline

    def get_json(self, path: str, *, installation_id: int | None = None):  # type: ignore[no-untyped-def]
        return [{"body": r["body"]} for r in self.reviews]

    def post_json(self, path: str, body: dict, *, installation_id: int | None = None):  # type: ignore[no-untyped-def,type-arg]
        if self.reject_inline and body.get("comments"):
            raise GitHubValidationError("line must be part of the diff", status=422)
        self.reviews.append(body)
        return {"id": len(self.reviews), "html_url": f"https://x/{len(self.reviews)}"}


def _report() -> ReviewReport:
    finding = Finding(
        file="pkg/calc.py",
        line=2,
        severity=Severity.HIGH,
        category=ReviewCategory.CORRECTNESS,
        title="raises on None",
        body="b",
    )
    return ReviewReport(findings=(finding,), summary="One issue.")


def test_publishing_twice_posts_once() -> None:
    github = FakeGitHub()
    publisher = ReviewPublisher(github)  # type: ignore[arg-type]
    first = publisher.publish(_report(), repo="acme/calc", pr_number=7, head_sha="abc")
    second = publisher.publish(_report(), repo="acme/calc", pr_number=7, head_sha="abc")
    assert first.published and first.inline_comments == 1
    assert not second.published and second.skipped_reason == "already published"
    assert len(github.reviews) == 1
    assert review_marker("abc") in str(github.reviews[0]["body"])


def test_a_new_commit_is_a_new_review() -> None:
    github = FakeGitHub()
    publisher = ReviewPublisher(github)  # type: ignore[arg-type]
    publisher.publish(_report(), repo="acme/calc", pr_number=7, head_sha="abc")
    assert publisher.publish(_report(), repo="acme/calc", pr_number=7, head_sha="def").published


def test_rejected_inline_comments_fall_back_to_the_body() -> None:
    github = FakeGitHub(reject_inline=True)
    result = ReviewPublisher(github).publish(  # type: ignore[arg-type]
        _report(), repo="acme/calc", pr_number=7, head_sha="abc"
    )
    assert result.published and result.fell_back_to_body
    assert "pkg/calc.py:2" in str(github.reviews[0]["body"])


def test_request_changes_is_opt_in() -> None:
    github = FakeGitHub()
    ReviewPublisher(github).publish(_report(), repo="a/b", pr_number=1, head_sha="x")  # type: ignore[arg-type]
    ReviewPublisher(github, request_changes=True).publish(  # type: ignore[arg-type]
        _report(), repo="a/b", pr_number=1, head_sha="y"
    )
    assert [r["event"] for r in github.reviews] == ["COMMENT", "REQUEST_CHANGES"]


# ---------- readiness under a hung dependency ----------


def test_the_readiness_ping_fails_fast_when_qdrant_hangs() -> None:
    """A frozen Qdrant accepts connections and never answers.

    The first ping inherited the client's 60 s timeout, so /ready hung and
    each probe held a server thread. The ping now has its own deadline.
    """
    import socket

    from codeai.indexing import QdrantVectorStore

    black_hole = socket.socket()
    black_hole.bind(("127.0.0.1", 0))
    black_hole.listen(8)  # accepts at the TCP level, never replies
    try:
        store = QdrantVectorStore(url=f"http://127.0.0.1:{black_hole.getsockname()[1]}")
        started = time.perf_counter()
        with pytest.raises(OSError):  # TimeoutError is an OSError
            store.ping(timeout=0.5)
        assert time.perf_counter() - started < 2.0
    finally:
        black_hole.close()


def test_embedded_mode_is_always_ready() -> None:
    from codeai.indexing import QdrantVectorStore

    assert QdrantVectorStore(location=":memory:").ping() is True
