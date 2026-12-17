"""Server-Sent Events: streaming progress from server to client.

The format is plain text over an ordinary HTTP response that is simply
never closed until the server is done:

    event: tool_call
    data: {"name": "search_code", "arguments": {"query": "..."}}

    event: answer
    data: {"answer": "...", "citations_valid": 3}

Each event is `field: value` lines ended by a blank line.

Why SSE rather than WebSockets
------------------------------
The traffic here is one-directional: the client asks once, the server
reports many times. SSE is exactly that and nothing more. It is ordinary
HTTP, so it passes through proxies, load balancers and corporate firewalls
that sometimes block the WebSocket upgrade; it reuses the API's normal
auth headers; and browsers reconnect automatically. A WebSocket buys a
channel back from client to server that nothing here would use.

Three rules for streaming responses
-----------------------------------
1. **Fail before the stream starts.** The status code goes out with the
   first byte. Once a 200 has been sent, a later error cannot become a 404
   — so every check that can fail (auth, rate limit, repository exists) is
   done before streaming begins, and anything after is reported in-band as
   an `error` event.
2. **Keep it alive.** Proxies close connections that go quiet, commonly
   after 60 seconds. A comment line (`: ping`) every 15 seconds keeps the
   connection open during a long model call without sending a real event.
3. **Stop working when the client leaves.** A user closing the tab should
   stop the agent, or the server pays for model calls nobody will read.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from typing import Any

from starlette.concurrency import iterate_in_threadpool

# Tells nginx-style proxies not to buffer the response. Buffering would
# hold every event back until the stream ends, defeating the point.
STREAM_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}

PING_SECONDS = 15


def event(name: str, data: dict[str, Any], event_id: str | None = None) -> dict[str, str]:
    """One SSE event in the form sse-starlette sends."""
    message = {"event": name, "data": json.dumps(data, default=str)}
    if event_id is not None:
        message["id"] = event_id
    return message


async def from_blocking(iterator: Iterator[Any]) -> AsyncIterator[Any]:
    """Consume a blocking iterator without blocking the event loop.

    The agent is synchronous: each step blocks on a network call. Iterating
    it directly inside an async function would freeze the whole server —
    every other request, every other stream — until the step finished.
    `iterate_in_threadpool` runs each `next()` on a worker thread and hands
    the result back to the loop, which stays free in the meantime.
    """
    async for item in iterate_in_threadpool(iterator):
        yield item
