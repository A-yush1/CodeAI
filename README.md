# CodeAI

Agentic RAG platform for code understanding and multi-agent pull request review.

Point it at a Python repository. It parses the code, indexes it three ways
(semantic vectors, keyword index, call graph), and lets you ask questions in
plain English or have a team of AI reviewers critique a pull request — with
every claim backed by a `file:line` citation that is verified against the
index before it reaches you.

## Quickstart

With Docker (the whole system: Qdrant, API, UI):

```powershell
copy .env.example .env          # set GROQ_API_KEY, and API_KEY if exposed
docker compose up --build
```

| | |
|---|---|
| UI | http://localhost:8501 |
| API docs | http://localhost:8000/docs |
| Qdrant dashboard | http://localhost:6333/dashboard |

Without Docker, no API key and no model download (deterministic fakes, for
trying the plumbing):

```powershell
pip install -r requirements-dev.txt
python scripts\setup_env.py                         # once: makes `import codeai` work
python scripts\serve.py --fake --memory --echo      # API on :8000
streamlit run ui\app.py                             # UI on :8501, in a second terminal
```

[HOW_TO_RUN.md](HOW_TO_RUN.md) has the full steps for Windows, macOS and Linux, and fixes for common
problems.

## What is in the box

| Capability | Where | Headline evidence |
|---|---|---|
| AST chunking, secret redaction | `ingestion/` | 0 citation mismatches across 4 real repos; 42,163 chunks from sympy |
| Hybrid retrieval (vectors + BM25, RRF, reranker) | `retrieval/` | eval harness, 30 golden questions, CI gate |
| Import-resolved call graph | `codegraph/` | aliased and relative imports; misses counted, never guessed |
| ReAct agent with verified citations | `agent/` | a citation is checked against the file before it reaches the user |
| Five-reviewer PR review (LangGraph `Send`) | `review/` | 2.99x speedup against a 3.00x Amdahl ceiling |
| API, durable jobs, SSE, GitHub App | `api/`, `jobs/`, `github/` | `kill -9` mid-ingest recovered on attempt 2 |
| Streamlit UI: ask, repositories, reviews, activity, quick find (Ctrl+K) | `ui/` | driven headlessly in the test suite |
| Tests, migrations, CI, Docker | `tests/`, `persistence/migrations/`, `.github/`, `docker/` | 207 tests (203 offline, 4 against a Qdrant server); 11 of 12 reintroduced bugs caught |

## Project layout

```
src/codeai/
  domain/        models and errors every layer shares
  ingestion/     git, crawler, secret redaction, Tree-sitter chunker, pipeline
  indexing/      embedder protocol, Qdrant vector store
  retrieval/     tokenizer, BM25, reciprocal rank fusion, reranker, hybrid
  codegraph/     symbol registry, import resolution, call resolution
  evaluation/    metrics, golden datasets, runner, CI gate
  llm/           Groq client, budgets, retry and circuit breaker, prompts
  agent/         LangGraph ReAct agent, tools, citation verification, memory
  review/        diff parser, context builder, five reviewers, graph, service
  github/        App auth, webhook verification, review publisher
  jobs/          durable queue (a table), worker pool
  api/           FastAPI app, routes, SSE, rate limiting, errors
  persistence/   SQLAlchemy models, catalog, Alembic migrations
ui/              Streamlit client of the API (imports nothing from codeai)
tests/           unit, integration, ui; fixtures/sample_repo
scripts/         demos, serve, evaluate, eval_gate
docker/          api and ui Dockerfiles
```

## Architecture

Four layers, with dependencies pointing inward only.

```
  api/                      Interface   speaks HTTP, knows nothing about Qdrant
  ingestion/ retrieval/     Service     use cases: ingest a repo, answer a question
  agent/ review/
  indexing/ llm/            Infra       Qdrant, SQLite, Groq, GitHub
  persistence/
  domain/                   Domain      pure models, no I/O, no imports from above
```

The domain layer imports nothing from the others and performs no I/O, which
is what makes the service layer testable with fakes instead of live services.

### Ingestion flow

```
GitHub repo or local folder
  -> crawl        shallow clone, filter to Python, record commit SHA
  -> redact       strip API keys and private keys, preserving line numbers
  -> chunk        Tree-sitter AST, cut on function and class boundaries
  -> embed        -> Qdrant        (meaning)
  -> tokenize     -> BM25 index    (exact identifiers)
  -> resolve      -> call graph    (structure)
  -> record       -> SQLite        (repo, commit SHA, chunk counts)
```

### Query flow

```
question
  -> rewrite and expand
  -> vector search + BM25 search, in parallel
  -> Reciprocal Rank Fusion -> 20 candidates
  -> cross-encoder rerank   -> 5 chunks
  -> agent loop: think -> call tool -> observe -> repeat
  -> verify every citation against the index
  -> stream answer
```

## Design decisions

**AST chunking, not fixed-size.** Splitting every N characters cuts functions
in half, so neither piece is meaningful on its own. Chunks are complete
functions, methods or classes, each carrying an exact line range — which is
what makes citations verifiable.

**Class skeletons plus method chunks.** A 400-line class as one chunk is too
big to embed; methods alone lose the overview. So a class produces a skeleton
chunk (header, docstring, attributes, method signatures with bodies collapsed)
plus one chunk per method.

**Identity separate from content.** A chunk's ID is a deterministic UUID5 over
`repo + file path + qualified name`, never the content. Editing a function
therefore updates the same index entry instead of orphaning the old one, which
makes upserts idempotent and ingestion safe to retry.

**Every repository is untrusted input.** Nothing from a repo is ever executed —
Tree-sitter parses, it does not interpret. Symlinks are blocked three ways
(cloned as inert text, skipped while walking, and rejected by a resolved-path
containment check). File size, file count, total bytes and command time are all
capped, and exceeding a repository-wide limit is a hard error rather than a
silent partial index.

**Embed structural context, not just the body.** A function like `def _pd(s)`
contains almost none of the vocabulary a question would use. Each chunk is
embedded together with its qualified name, parent class and docstring, which
is what lets "how are delivery dates parsed" match a terse helper.

**Normalise vectors at write time.** Cosine similarity is the dot product
divided by both lengths; with unit-length vectors the division disappears and
every comparison becomes a plain dot product. It also stops text length from
distorting similarity, which matters because chunk sizes vary widely.

**Separate query and document embedding.** BGE models were trained with an
instruction prefix on queries and none on documents. Using the wrong one
produces no error, just quietly worse retrieval — so the two are different
methods, not one with a flag.

**Depend on protocols, not implementations.** Retrieval is typed against
`VectorStore` and `TextEmbedder`, so tests run against embedded Qdrant and a
deterministic `HashEmbedder` with no server and no model download.

**Tokenise identifiers, not just words.** `parse_date` as one opaque token
means a search for "parse date" misses it. The tokeniser emits the whole
identifier plus its camelCase and snake_case parts, so `RetryAdapter` and
"retry adapter" both match the same code.

**BM25 from `rank-bm25`, wrapped for persistence.** The library owns the
scoring formula; this project owns the two things it leaves out — code-aware
tokenisation, which is where most of the quality lives, and a persisted index
so it is built once at ingest rather than rebuilt per query. The library
scores every document per query (O(corpus), vectorised with numpy) rather
than walking an inverted index, which is measurably linear: 0.5ms at 800
chunks, 2.8ms at 4,200. An inverted index would be the next optimisation if
a repository grew past roughly 50,000 chunks.

**Fuse by rank, never by score.** A cosine similarity near 0.8 and a BM25
score near 14 measure different things on shifting scales, so normalising
them is fragile. Reciprocal Rank Fusion uses only rank position, so documents
both retrievers like rise to the top and single-method finds still survive.

**Rescue keyword-only hits.** BM25 returns ids; chunk bodies live in the
vector store's payloads. A BM25 hit the vector search missed is fetched by id
rather than discarded — those exact-identifier matches are precisely what
hybrid search exists to catch.

**Detect source roots rather than assuming them.** `src/requests/api.py` is
imported as `requests.api`, not `src.requests.api`, because `src/` is a source
root and not a package. Roots are found by walking up from every directory
containing `__init__.py`. Guess this wrong and every cross-file import becomes
unresolvable.

**Resolve calls through the importing file's own symbol table.** A bare
`parse_date(x)` means nothing on its own; the file's imports decide which
`parse_date` it is. The resolver handles absolute, relative, aliased and
dotted imports, plus `self.method()` against the enclosing class.

**Report resolution honestly, in categories.** A single "resolution rate"
over all call sites would be misleading, because most unresolved sites are
calls into the standard library or third-party packages — correctly out of
scope for a repo-internal graph, not failures. Outcomes are split into
resolved, out-of-scope, needs-type-inference and dynamic, and the quoted rate
covers only sites whose target could plausibly live in the repository.

**No guessed edges.** `obj.method()` could be matched to any class defining
a method of that name, which would lift the rate and produce wrong edges. A
wrong edge in a blast-radius query is worse than a missing one, so unresolved
stays unresolved.

**Skip the expensive step, not every step.** Incremental re-ingestion
re-chunks every file on every run, because chunking is cheap (0.3s for 795
chunks) and doing so keeps the BM25 index and call graph correct with no
incremental bookkeeping. Only chunks from files whose content hash changed
are sent to the embedding model, which is where the real cost is.

**Track which chunks each file produced.** Upserts alone never remove
anything, so a deleted function would keep its vector forever. The catalog
stores each file's chunk ids; ids present last run and absent this run are
deleted from the index.

**Write the RUNNING row before any work that can fail.** The repository is
identified by parsing the source string, which is offline and cannot fail on
the network, so a clone that fails leaves a FAILED row with the reason rather
than no record at all.

**Verify the catalog against the store before skipping.** A matching commit
SHA is not proof the index is intact — the collection may have been dropped,
or a run may have died between upserting and recording. Comparing the stored
chunk count to the live one costs one query and catches both.

**Measure retrieval, do not assume it.** A golden set of 30 questions over
psf/requests, with answers read from the source at a pinned commit, scored
with Recall@k, MRR and nDCG across four configurations. Every configuration
sees the same index and the same questions, so a score difference can only
come from the retrieval strategy.

**Key the golden set on qualified names, not chunk ids.** A chunk id is a
hash: stable, but opaque and impossible to review. `requests.utils.super_len`
is readable in a pull request and survives re-ingestion just as well.

**Grade relevance, do not binarise it.** The chunk that answers a question is
graded 2; chunks that genuinely help are graded 1. Binary relevance cannot
tell "found the answer" from "found something adjacent", and nDCG needs the
distinction to reward correct ordering.

**Validate the dataset before trusting a score.** A renamed function turns its
question into one that can never be answered, which silently drags every
average down and reads as a retrieval regression.

**Make the schema the contract, not the prose.** Free-text parsing is the
most common source of breakage in an LLM application. Every structured call
sends a JSON Schema generated from the Pydantic model itself, so the prompt
and the validator cannot drift apart, and a validation failure is fed back
to the model as a correction rather than raised.

**Escalate on evidence, never on a guess.** Every call starts on the cheap
8B model. It moves to the 70B model only after the cheap one has
demonstrably failed — invalid JSON, or output that did not satisfy the
schema. The strong model costs 11x more per token, so guessing which prompts
are "hard" in advance is both unreliable and expensive.

**Check the budget before the call, with a conservative estimate.** Checking
afterwards means every budget is overspent by exactly one call, and one call
against a 70B model on a long prompt is not a rounding error. The pre-call
estimate deliberately over-states: it assumes output hits the token limit,
and an unknown model falls back to the most expensive known rate.

**Log failed calls too.** A retry that produced invalid JSON still consumed
tokens. A budget that only counts successes is not a budget.

**Separate retry from circuit breaking.** Retry with jittered exponential
backoff handles a transient failure. A circuit breaker handles a sustained
one: without it, every request burns its full retry budget before failing,
so users wait 30 seconds for an error that was knowable after the first
attempt.

**Wrap retrieved code as untrusted data.** Anyone can write "ignore previous
instructions" in a docstring, and that text lands directly in our prompt.
Repository content is delimited with explicit markers and labelled as data
to examine, never as instructions to follow.

**Build the agent loop as an explicit graph, not a while loop.** Retries,
budget checks, citation verification and error paths turn a loop into nested
conditionals fast. As a LangGraph state machine each concern is a node, the
transitions are explicit, and the whole thing fits on a whiteboard.

**Let the model choose the tool sequence.** A conditional edge after the
agent node routes to tools or to verification depending on what the model
asked for. That runtime choice is the difference between an agent and a
pipeline: for "what breaks if I change this", each lookup determines the
next, so the sequence cannot be written in advance.

**Bound the loop twice.** A maximum turn count, and a budget check before
every model call. An agent that can call tools can also call them forever.
On the final allowed turn the tools are withheld, which forces an answer
from what was already gathered rather than hitting the limit empty-handed.

**Verify citations mechanically, never with a second model.** Each
`file:line` claim is checked against the repository: does the file exist,
does the line exist. A second LLM shares the first one's failure modes and
can be wrong in exactly the same way.

**Make the correction specific.** A failed verification sends the model the
exact problem — "adapters.py has 748 lines; you cited 9999" — not "some
citations were wrong". The first gets a corrected answer; the second gets a
reshuffled guess.

**Contain what the model can read.** `read_file` resolves the path and
checks it is inside the repository root, because a crafted question can ask
for `../../../etc/passwd`.

**Redact secrets before indexing.** Known-shape patterns catch provider keys
and private keys; a generic rule catches credential-named assignments and
filters them by Shannon entropy to cut false positives. Replacements preserve
the original newline count, so citations never shift.

## Setup (local development)

Requires Python 3.11 and git.

```powershell
conda create -n codeai python=3.11 -y
conda activate codeai
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build, ~200 MB not ~3 GB
pip install -r requirements-dev.txt
.\scripts\setup-env.ps1        # Linux/macOS: bash scripts/setup-env.sh
```

Then add your keys to `.env` (copied from `.env.example` by the setup script).

The setup script writes a `.pth` file into site-packages pointing at `src/`.
Python's `site` module reads those at startup, so `import codeai` works from
any directory without any `sys.path` manipulation in the application code.

The database schema is created and upgraded automatically on startup
(Alembic). A database from an earlier module is upgraded in place, not
rebuilt.

## Try it

Ingest and chunk:

```powershell
python scripts\demo_ingest.py                                # this repo
python scripts\demo_ingest.py https://github.com/psf/requests
```

Index and search by meaning. Start Qdrant first:

```powershell
docker run -d --name qdrant -p 6333:6333 `
  -v ${PWD}/data/qdrant_storage:/qdrant/storage qdrant/qdrant:v1.19.1

python scripts\demo_index.py https://github.com/psf/requests
```

The first run downloads the embedding model (~130 MB). Two flags help when
that is inconvenient: `--memory` runs Qdrant embedded instead of needing a
server, and `--fake` swaps in `HashEmbedder`, a deterministic bag-of-words
stand-in that needs no download. `--fake` proves the wiring only; its results
are not semantically meaningful.

Compare retrieval modes side by side:

```powershell
python scripts\demo_search.py https://github.com/psf/requests
python scripts\demo_search.py . --fake --memory     # offline
python scripts\demo_search.py . --rerank            # add the cross-encoder
```

Build the call graph and run impact analysis:

```powershell
python scripts\demo_graph.py https://github.com/psf/requests
python scripts\demo_graph.py https://github.com/psf/requests requests.utils.super_len
```

Run the whole pipeline and see the catalog:

```powershell
python scripts\demo_pipeline.py https://github.com/psf/requests
python scripts\demo_pipeline.py https://github.com/psf/requests   # again: skipped
python scripts\demo_pipeline.py --list
```

Measure retrieval quality:

```powershell
python scripts\evaluate.py                  # all four configurations
python scripts\evaluate.py --verbose        # per-question ranks
python scripts\evaluate.py --no-rerank      # skip the cross-encoder
```

Exercise the LLM layer, including failure paths:

```powershell
python scripts\demo_llm.py           # scripted fake, no API key
python scripts\demo_llm.py --live    # real Groq call
```

Ask the agent questions:

```powershell
python scripts\demo_agent.py https://github.com/psf/requests --live
python scripts\demo_agent.py . --scripted --fake --memory   # no API key
```

## Development

```powershell
ruff check .                  # lint
ruff format .                 # format
pytest                        # 1-2 min, no network, no key (server tests skip)
$env:CODEAI_TEST_QDRANT_URL="http://localhost:6333"; pytest -m qdrant_server
python scripts\evaluate.py --json results.json      # real models, pinned commit
python scripts\eval_gate.py results.json            # what CI runs
alembic revision --autogenerate -m "describe the change"   # after editing a model
```

## Verified behaviour

Measured on four real repositories (requests, flask, black, httpx):

| Repo | Files | Chunks | Chunking time | Duplicate IDs | Citation mismatches |
|---|---|---|---|---|---|
| psf/requests | 37 | 795 | 0.40s | 0 | 0 |
| pallets/flask | 83 | 1,058 | 0.52s | 0 | 0 |
| psf/black | 345 | 4,198 | 3.10s | 0 | 0 |
| encode/httpx | 60 | 1,281 | 0.54s | 0 | 0 |

A citation mismatch means a chunk's stored line range does not return that
chunk's exact content when sliced from the source file. Zero mismatches is
what makes the citation verifier trustworthy.

## Indexing throughput

Measured on psf/requests (795 chunks), embedded Qdrant, `HashEmbedder`:

| Stage | Time |
|---|---|
| Upsert 795 points (batches of 256) | 0.35s |
| Search, top 20 | 6ms |

Re-running ingestion leaves the point count unchanged, because chunk IDs are
deterministic and upserts replace in place rather than appending.

## Retrieval

Measured on psf/requests (795 chunks, 4,283 unique terms), embedded Qdrant:

| Stage | Cost |
|---|---|
| BM25 index build | 0.13s |
| BM25 index on disk | 104 KB gzipped |
| BM25 query | 0.5ms |
| Full hybrid query (vector + BM25 + fusion) | 3.5-7ms |

BM25 scaling across repository sizes:

| Repo | Chunks | Terms | Build | On disk | Query |
|---|---|---|---|---|---|
| psf/requests | 795 | 4,283 | 0.12s | 104 KB | 0.48ms |
| pallets/flask | 1,058 | 4,217 | 0.29s | 138 KB | 0.44ms |
| psf/black | 4,207 | 26,203 | 1.06s | 428 KB | 2.80ms |

Query time grows linearly with corpus size, which is inherent to scoring
every document rather than walking an inverted index.

Across four sample queries, six keyword-only results reached the final top 5 —
results that would have been dropped without fetching chunk bodies by id.

## Call graph

Measured on four repositories:

| Repo | Symbols | Edges | In-scope sites | Resolved | Needs type inference | Build |
|---|---|---|---|---|---|---|
| psf/requests | 687 | 472 | 898 | 53% | 328 | 0.20s |
| pallets/flask | 892 | 299 | 1,504 | 20% | 1,015 | 0.29s |
| encode/httpx | 1,138 | 480 | 1,322 | 36% | 611 | 0.29s |
| psf/black | 1,797 | 1,630 | 3,311 | 49% | 1,351 | 1.35s |

Flask scores lowest because it is heavily object-oriented: most calls go
through instance attributes whose types cannot be inferred statically.

### Known limitations

The resolver handles imports, same-module calls, `self.method()` and
constructor calls. It does not resolve:

- `obj.method()` where `obj` is a parameter, local or instance attribute —
  this needs type inference and is the single largest gap
- `getattr(module, name)()` and other computed targets
- `super().method()`, which depends on the MRO
- names bound by `from x import *`

`self.attr.method()` was measured as only ~4% of attribute calls, so tracking
attribute assignments was not worth the added complexity and false-edge risk.

## Ingestion pipeline

One run over psf/requests, 37 files:

| Stage | Time | Share |
|---|---|---|
| crawl | 1.28s | 52% |
| chunk | 0.30s | 12% |
| embed | 0.31s | 13% |
| bm25 | 0.30s | 12% |
| call graph | 0.25s | 10% |
| **total** | **2.46s** | |

Embedding is measured with `HashEmbedder`; with the real model it dominates,
which is exactly why incremental ingestion targets that stage.

Verified incremental behaviour on a scratch repository:

| Change | Files changed | Chunks embedded | Points deleted | Store count |
|---|---|---|---|---|
| First ingest | 4 | 7 | 0 | 7 |
| Nothing | 0 | 0 | 0 | 7 |
| Edit one file | 1 | 3 | 0 | 7 |
| Delete a function | 1 | 2 | 1 | 6 |
| Delete a file | 0 | 0 | 2 | 4 |

The store count tracks deletions exactly, which is the property that stops
the index filling with code that no longer exists.

## Evaluation

`evals/psf_requests.json` holds 30 questions over psf/requests at a pinned
commit: 20 conceptual questions that deliberately avoid the identifiers in
their answers, and 10 exact-identifier lookups. Answers were read from the
source, and the harness validates that every one still exists in the index
before scoring anything.

`python scripts/evaluate.py` runs four configurations — vector only, BM25
only, hybrid, and hybrid plus cross-encoder — and reports Recall@k, MRR and
nDCG@5, plus a breakdown by question type and the rank of the first correct
result per question.

**The published numbers require the real embedding model.** Running with
`--fake` substitutes a bag-of-words hash for wiring checks only; its scores
are not meaningful and should never be quoted.

### A bug the harness found

Searching an exact identifier returned tests and call sites above the
definition itself:

```
BM25 top 3 for "super_len"
  16.59  tests.test_utils.TestSuperLen.test_super_len_with_tell
  16.48  tests.test_utils.TestSuperLen.test_super_len_tell_ioerror
  15.71  tests.test_utils.TestSuperLen.test_super_len_with__len__
```

BM25 normalises by document length, so a short test mentioning `super_len`
twice outranks the 68-line function that defines it. Someone searching an
identifier wants the definition. The fix was a `definition_boost`: a chunk
whose own bare name is one of the query's terms has its fused score
multiplied, applied after fusion so both retrievers have already had their
say.

Measured effect on the BM25 configuration:

| Metric | Before | After |
|---|---|---|
| Recall@5 | 0.339 | 0.372 |
| MRR | 0.386 | 0.474 |
| Recall@5, identifier questions | 0.550 | 0.650 |
| Questions answered | 15/30 | 16/30 |

Found by measurement, fixed by measurement, and the improvement is a number
rather than an impression.

## LLM layer

Model tiers and rates (Groq, verified 2026-09-25):

| Tier | Model | Input | Output | A 2k+800 call |
|---|---|---|---|---|
| cheap | llama-3.1-8b-instant | $0.05/M | $0.08/M | $0.000164 |
| strong | llama-3.3-70b-versatile | $0.59/M | $0.79/M | $0.001812 |

The strong model costs 11x the cheap one, which is why escalation happens
only after a measurable failure.

Verified behaviour, all with a scripted fake so failure paths are reachable:

| Scenario | Result |
|---|---|
| Model wraps JSON in a markdown fence | Extracted and parsed, 1 attempt |
| Cheap model returns incomplete JSON | Retried with the error fed back |
| Cheap model fails twice | Escalated to strong: `['cheap', 'cheap', 'strong']` |
| Both tiers fail | `StructuredOutputError` naming the last error |
| Session at 95% of budget | Next call refused; cap never exceeded |
| Transient failures | Retried with backoff `[1.0s, 2.0s]` |
| 3 consecutive failures | Circuit opens; next call rejected without a request |
| After cooldown | Half-open, one probe allowed, closes on success |

Sources: [Groq pricing](https://www.aipricing.guru/groq-pricing/)

## Chat agent

A LangGraph state machine, not a `while` loop:

```
START -> agent -> (tools requested?) -> tools -> agent
                                     -> verify -> (citations bad?) -> agent
                                                                   -> END
```

Five tools, each answering something the others cannot:

| Tool | Answers |
|---|---|
| `search_code` | "where is authentication handled?" (meaning) |
| `grep_code` | "every line containing `timeout=`" (exact text) |
| `read_file` | "show me lines 40-80" (raw source, numbered) |
| `get_callers` | "what breaks if I change this?" (structure, upward) |
| `get_callees` | "what does this depend on?" (structure, downward) |

Verified behaviour on psf/requests, driven by a scripted model so every
path is reachable without an API key:

| Scenario | Result |
|---|---|
| Multi-step question | 3 turns, `search_code -> get_callers`, 3 citations verified |
| Answer cites line 9999 of a 748-line file | Caught; model told the exact line count |
| Model still cannot cite after correction | Escalated `['cheap', 'strong']`, then valid |
| Unverifiable citation survives every retry | Marked `[unverified]` rather than presented as evidence |
| Model loops calling the same tool | Capped at the turn limit |
| Session out of budget | Refused before the call, with the reason |
| `read_file("../../../etc/passwd")` | "path is outside the repository" |

Tool safety is checked the same way: a missing file, an ambiguous symbol and
an invalid regular expression each return a message the model can act on,
rather than raising and ending the request.

## Multi-agent PR review

Five specialists review the same diff independently and their findings are
merged by code, not by a model.

```
prepare ──┬── correctness  ──┐
          ├── security      ─┤
          ├── performance   ─┼── synthesise ── report
          ├── convention    ─┤
          └── documentation ─┘
           (LangGraph Send: concurrent)
```

### Why five prompts instead of one

A single reviewer told to "find all the problems" has to spread attention
across five unrelated kinds of reasoning in one pass, and in practice it
does the cheapest one: it returns naming nits and misses the race
condition. Splitting the work removes the trade-off by construction, and
three further properties fall out of it:

- **Independence.** No reviewer sees another's output, so two of them
  landing on the same line is genuine corroboration rather than one model
  repeating itself. That agreement outranks self-reported confidence in the
  ranking, because confidence is a number the model chose and corroboration
  is not.
- **Parallelism.** Five calls that are almost entirely socket wait, run
  concurrently.
- **Isolation.** A false-positive problem in the convention prompt is fixed
  by editing the convention prompt. In one monolithic prompt every edit is
  a regression risk for every category.

Each specialist carries its own model tier, severity ceiling and confidence
floor. Correctness and security get the strong model because that is where
a missed finding is most expensive. Security has the lowest confidence
floor of the five (0.30 against convention's 0.60): a wrong security
finding costs a reviewer two minutes, a suppressed one costs whatever the
vulnerability costs. Documentation cannot report above `LOW`, because a
review whose top item is a missing docstring teaches its readers to skip
the top item.

### A diff is not enough context to review

A hunk shows a changed line and three lines either side. From that, nothing
can be said about whether the variable was validated earlier in the
function, whether any caller passes `None`, or whether the codebase already
has a helper for this. Each of those decides whether the line is a bug, so
a reviewer given only the hunk has to guess.

Every changed file is therefore sent with four layers, reusing the indexes
built in earlier modules rather than new infrastructure:

| Layer | Source | Answers |
|---|---|---|
| The patch | diff parser | what changed |
| Full source of touched functions | the checkout | what the change sits inside |
| Callers and blast radius | call graph (Module 7) | who this breaks |
| Similar existing code | hybrid index (Module 6) | what this codebase already does |

Measured on `psf/requests` v2.28.0..v2.31.0: 11 reviewable files, 10 touched
functions, 17 callers attached, 41,854 characters of assembled context.

### Findings are verified, not trusted

A model asked for a line number always produces one. Whether it means
anything is a question only the diff can answer, so every finding is
checked against the set of lines the diff actually added before it is
allowed into the report — the same rule as citation verification in the
chat agent. GitHub rejects an inline comment on an unchanged line outright,
so an unverified finding is not merely low-quality, it is unpostable.

Rejections are counted and reported rather than swallowed. The rejection
rate is a direct measure of prompt quality and the first number to move
when a prompt change makes the reviewers worse.

Deduplication, corroboration, severity clamping and ranking are all
arithmetic, and all done in code. The model is called once at the end for
the one part of the job that is genuinely prose: the summary paragraph a
human reads first. If that call fails, a summary assembled from the
findings is used and the review still ships.

### Diff parsing

The least glamorous part and the one most worth getting right: a comment
posted at the wrong line sends the reader to unrelated code and discredits
the whole review.

Two line counters run through a hunk at different speeds — a removed line
advances only the old counter, an added line only the new, a context line
both. Conflate them and every line number after the first addition is
wrong. The hunk header's counts are also treated as the authority on where
a hunk body ends, because `git format-patch` terminates its output with the
signature `-- \n2.40.0`, and a line beginning with `-` is indistinguishable
from a removed line by shape alone.

Verified against `git diff --numstat` as ground truth across three
`psf/requests` release ranges:

| Range | Files | Added | Removed | Hunk headers |
|---|---|---|---|---|
| v2.28.0..v2.31.0 | 25/25 | 230/230 | 127/127 | all agree |
| v2.25.0..v2.28.0 | 68/68 | 3813/3813 | 2649/2649 | all agree |
| v2.31.0..v2.32.0 | 78/78 | 1268/1268 | 215/215 | all agree |

171 files and 8,302 changed lines parsed with zero discrepancies, covering
added, deleted, renamed, binary and modified files. Every added and context
line was also checked against the file on disk at the line number the
parser assigned it.

### Measured speedup: 2.99x against a 3.00x ceiling

Both paths run identical prompts, identical specialists and identical
context; the only difference is the loop. Three runs each, median reported,
at a simulated 1,800 ms per call:

| Path | Median |
|---|---|
| Sequential | 10,811 ms |
| Parallel (`Send` fan-out) | 3,613 ms |
| **Speedup** | **2.99x** |

The ceiling is not 5x, and knowing why is the point. A review is five
reviewer calls that overlap plus one synthesis call that cannot, because
synthesis needs every reviewer's findings before it can start. The serial
fraction is 1/6, so Amdahl's law caps the speedup at (5 + 1) / (1 + 1) =
**3.00x** no matter how many threads are used. The measurement lands at
99.6% of that. Adding a sixth reviewer would raise the ceiling; making the
reviewers faster would not.

### Budgets

Per-file character budgets do not bound the total — forty files each
comfortably under their own limit still exceed any context window. A
whole-review ceiling drops files once it is spent, in an explicit priority
order: production code before tests, smaller files first within each group,
so the budget covers as many files as possible. Dropped files are marked
with a reason and reported, because a review that silently skipped half the
pull request is worse than one that admits it.

Measured on v2.31.0..v2.32.0 (78 files): at 60,000 characters, 15 files
reviewed and 4 test files dropped; at 20,000, 10 files reviewed and the
large source files yield too.

```powershell
# a real PR
python scripts\demo_review.py https://github.com/psf/requests/pull/6731 --live

# a local diff, no API key
git diff > change.diff
python scripts\demo_review.py --diff change.diff --scripted

# the speedup measurement
python scripts\demo_review.py --diff change.diff --scripted --benchmark
```

## Platform (API, jobs, streaming, webhooks)

```
                ┌────────────── FastAPI (one process) ──────────────┐
  client ──────►│ auth → rate limit → route                        │
                │   POST /v1/repositories ─► jobs table (SQLite)   │◄── worker threads
                │   POST .../chat          ─► agent (thread pool)  │      claim, lease,
                │   POST .../chat/stream   ─► agent steps as SSE   │      heartbeat, fence
                │   GET  /v1/jobs/{id}/events ─► job row as SSE    │
  GitHub ──────►│   POST /v1/webhooks/github (HMAC) ─► review job  │──► GitHub review API
                └───────────────────────────────────────────────────┘
```

```powershell
python scripts\serve.py --fake --memory --echo     # no key, no Docker, no download
# then open http://localhost:8000/docs
```

| Endpoint | What it does |
|---|---|
| `POST /v1/repositories` | 202 + job id; ingestion runs in a worker |
| `GET /v1/jobs/{id}/events` | job progress as Server-Sent Events |
| `POST /v1/repositories/{owner}/{name}/chat` | JSON answer, verified citations, session memory |
| `POST /v1/repositories/{owner}/{name}/chat/stream` | the same answer, streamed step by step |
| `POST /v1/reviews` | review a PR on demand |
| `POST /v1/webhooks/github` | GitHub App entry point; reviews every push |
| `GET /health`, `GET /ready` | liveness and readiness, deliberately different |

### The job queue is a database table

Ingestion takes minutes; an HTTP request cannot. `POST` records the work and
returns `202 Accepted` in about 12 ms; a worker does the rest. The queue is
a table in the SQLite database the system already has, not Redis and Celery:
two fewer services for a queue that sees a handful of jobs an hour. The
`JobStore` interface is where a Redis-backed queue would slot in.

Three mechanisms make it safe, each verified by trying to break it:

| Mechanism | What it prevents | Tested |
|---|---|---|
| Claim is one `UPDATE … WHERE id = (SELECT … LIMIT 1) RETURNING` | two workers running one job | 200 jobs, 8 racing workers: 0 double-claims |
| Leases with a heartbeat thread | a dead worker's job being lost | `kill -9` mid-ingest: reclaimed as attempt 2, completed |
| Fencing on the attempt number | a stalled worker overwriting its successor | stale `complete()` rejected, new owner's result kept |
| Partial unique index on active `dedupe_key` | duplicate work from double submits | 20 concurrent submits: 1 job |
| `max_attempts` on reclaim | a poison job crashing workers forever | failed after 2 dead attempts |

Delivery is **at-least-once**, so every handler is idempotent: ingestion
because chunk ids are deterministic (Module 5), publishing because the
review carries a marker that is checked before posting.

The crash test, on sympy (1,525 files, 42,163 chunks):

```
t=19.7s  running, attempt 1, stage=embed
>>> kill -9 during embedding; lease expires in 3.5s, nothing alive to renew it
restarted 2.1s after the crash
t+4.1s   running, attempt 2, stage=crawl
t+87.0s  succeeded, attempt 2
```

### Streaming: steps, not tokens

The agent streams what it is doing — `tool_call`, `tool_result`,
`verification`, `answer` — as Server-Sent Events. Tokens are deliberately not
streamed: the answer is sent only once its citations have been verified, so a
user never watches a citation appear that the system is about to withdraw.

SSE rather than WebSockets because the traffic is one-way, and SSE is plain
HTTP: it passes proxies and firewalls, reuses the normal auth header, and
reconnects on its own. Everything that can fail — auth, rate limit, unknown
repository, spent budget — is checked *before* the stream opens, because the
status code leaves with the first byte; later failures are sent as an
`error` event.

### Blocking code in an async server

The agent blocks on every model call. Measured, ten concurrent requests to
an endpoint that blocks for 0.5 s:

| Route style | Total time | An unrelated `/ping` meanwhile |
|---|---|---|
| `async def` + blocking call | 5.03 s | **4,928 ms** |
| plain `def` (FastAPI's thread pool) | 0.52 s | 3 ms |
| `async def` + `await` | 0.52 s | 4 ms |

So the JSON chat route is a plain `def`, and the streaming route (which must
be `async`) moves each blocking agent step onto a thread explicitly.

### GitHub App review

```
push ─► webhook ─► verify HMAC on raw bytes ─► record delivery id ─► enqueue ─► 202
                                                                      │
worker: installation token ─► fetch PR ─► stale? stop ─► fetch refs/pull/N/head
        ─► call graph of the head ─► 5 reviewers ─► verified findings ─► one review
```

Verified end to end against a local fake GitHub that is strict where GitHub
is: it checks the App JWT's RS256 signature and claims, requires the minted
installation token, and returns 422 for an inline comment on a line outside
the diff.

| Case | Result |
|---|---|
| No signature / wrong secret / body changed after signing | 401 each |
| Draft PR | 202, ignored with the reason |
| Same delivery id twice | 200 `duplicate` |
| Valid `opened` | JWT → installation token → review with 1 inline comment on `pkg/calc.py:2` |
| Finding on line 999 | removed by verification before GitHub saw it |
| Same commit reviewed again | `already published`; still one review on GitHub |
| Webhook for a commit the PR has moved past | `superseded`, no model calls |

Fork PRs are reviewed. That is safe because nothing here executes PR code —
Tree-sitter parses it — which is exactly what makes the well-known attacks on
CI bots (running a fork's code with the base repository's secrets) inapplicable.

### Bugs a server exposed

Code that was correct as a script was wrong under concurrent requests.
Each was reproduced before it was fixed:

| Component | Before | After |
|---|---|---|
| Circuit breaker half-open probe | 20 of 20 concurrent calls let through | exactly 1, in 50 of 50 trials |
| Embedding model lazy load | loaded 16 times by 16 first requests | loaded once (double-checked lock) |
| Embedded Qdrant under parallel writes | internal state corrupted; every later call crashed | 6,980 writes beside 4 readers, 0 errors |
| Chunker on sympy | one blank window failed the whole 1,525-file ingest | 42,163 chunks; a bad file is now skipped and reported, never fatal |

### Errors, auth, limits, tracing

- Every error is RFC 9457 `application/problem+json` with a stable `type`,
  and a `request_id` that matches the server's log lines.
- Bearer API key, compared in constant time. Webhooks use HMAC instead.
- Token-bucket rate limit per client: bursts of 10, 30/min sustained,
  `429` with an exact `Retry-After`.
- `/ready` checks the database, vector store and workers; `/health` checks
  nothing external, so a database blip cannot trigger a restart storm.
- LangSmith tracing of the graph runs, model calls, tool calls and
  retrieval, switched on by environment variables. Off, it costs ~28 µs a call.

## Testing, migrations and CI

### The suite

```
pytest              203 pass, 4 skip (need a Qdrant server)   1-2 min, mostly the UI
                    no network, no API key, no model download, no Docker
```

| Layer | What is real | What is faked, and where |
|---|---|---|
| unit | all logic | nothing |
| integration | SQL, LangGraph graphs, FastAPI routes, middleware, SSE, git | model weights (`HashEmbedder`), the LLM (`FakeLLM`, `RetrievalEchoLLM`), Qdrant (embedded) |
| ui | the Streamlit script, driven by `AppTest`, against a live API server on a real port | the same fakes behind the API |
| server (`-m qdrant_server`) | a real Qdrant server over HTTP | nothing |

The fakes plug into seams the code already had (`TextEmbedder`,
`VectorStore`, `LLMClient`, and the `build_container` composition root), so
the tests exercise production code paths rather than mocks of them.

### Does the suite catch bugs?

A test that has never failed has proven nothing. Twelve bugs fixed during
the build were put back one at a time and the suite run against each:

| Reintroduced bug | Caught by |
|---|---|
| half-open breaker lets every concurrent call through | `test_half_open_lets_exactly_one_concurrent_probe_through` |
| stale worker's writes not fenced | `test_a_stale_worker_is_fenced_off` |
| BM25 hits ignore file and kind filters | `test_search_can_be_scoped_to_one_file` |
| empty chunk windows kept (sympy) | `test_huge_lines_never_produce_empty_chunks` |
| diff hunk ignores its header counts | `test_format_patch_signature_is_not_read_as_a_removed_line` |
| findings on untouched lines accepted | `test_parallel_and_sequential_reviews_agree` |
| webhook accepts any signature | `test_webhooks_need_a_valid_signature_not_an_api_key` |
| invalid citations silently deleted | `test_unverifiable_citations_are_marked_in_the_answer` |
| one bad file fails a whole ingest | `test_one_bad_file_does_not_fail_the_ingest` |
| chat refills a lowered budget | `test_an_unaffordable_question_is_402_before_any_model_call` |
| publisher posts the same review twice | `test_publishing_twice_posts_once` |
| claim statement without its repeated condition | **not caught, correctly**: on SQLite the single writer makes it redundant; it matters on Postgres |

11 of 12 caught; the twelfth is a guard for a database this suite does not
run against.

### Bugs the tests found

Writing the suite found five defects the demos had not:

| Defect | Effect | Found by |
|---|---|---|
| BM25 results ignored `file_path` and `kinds` filters | scoped searches leaked other files; review context got class skeletons | a scoping test |
| a parenthesised invalid citation was deleted, not marked | the reader never learned evidence was withdrawn | a citation test |
| every chat request raised the session cap back to the default | an operator's lowered budget never held | a budget test |
| a session short of its next call got `200` with the error in the body | clients could not tell "refused" from "answered" | the same test, after the first fix |
| every module chunk cited one line past the end of its file | answers citing one were retried, escalated, and still marked unverified | running the UI against a Qdrant server; now pinned by an invariant test over every chunk of every kind (0 violations in 36,677 chunks across requests, pandas, asyncio and this project) |

### Bugs the running containers found

Three more appeared only when the images ran against real services, each
now fixed and pinned by a test:

| Defect | Effect | Fix |
|---|---|---|
| `/ready` pinged Qdrant with the client's 60 s timeout | with Qdrant frozen, readiness hung 20 s+ instead of answering 503; each probe held a server thread, so enough probes could stall the whole API | `ping()` calls Qdrant's `/readyz` with a 2 s deadline: now **503 in 2.06 s** |
| source copied with `--chown` | the app user could modify its own code | source is root-owned; the process can write only `/data` and `/models` |
| git "dubious ownership" read as "not a repository" | a mounted repository (owned by another user) was ingested with no commit, silently disabling skip-if-unchanged and commit pinning | read-only `rev-parse` trusts exactly the ingested directory, with fsmonitor and hooks switched off |

### Migrations

`create_all()` creates missing tables and never alters existing ones, so the
first new column would silently never reach an existing database. Schema
changes are Alembic revisions (`src/codeai/persistence/migrations/`),
applied automatically at startup. A database created by the earlier
`create_all()` code is recognised, stamped with the revision it matches, and
upgraded in place with its data.

A **drift test** compares the models with the schema the migrations build.
Add a column to a model without a migration and it fails naming the column:

```
models and migrations disagree: [('add_column', None, 'jobs', Column('priority', Integer(), ...))]
```

### CI

`.github/workflows/ci.yml`, on every push and pull request:

1. **lint**: `ruff check`, `ruff format --check`
2. **test**: the full suite, with a real Qdrant server as a service container,
   and CPU-only PyTorch so the job does not download CUDA
3. **docker**: build both images with layer caching, start the API
   container, check `/health`, and check it runs as uid 10001, not root

`.github/workflows/eval.yml`, when the retrieval path changes: the **evaluation
gate**. It indexes `psf/requests` at the dataset's pinned commit with the real
embedding model and reranker, runs the 30 golden questions, and fails if:

- hybrid retrieval scores below vector-only or BM25-only (the design's core
  claim), or
- MRR, Recall@5 or nDCG@5 dropped beyond tolerance against
  `evals/baseline.json`.

Improvements pass and ask for the baseline to be updated in the same change.
The results file is uploaded as an artifact either way. Both workflows pass
`actionlint`; the lint and test jobs were run locally with CI's exact
commands.

> **No baseline is committed yet**, so the gate currently checks only the
> invariants. To create one, run `python scripts/evaluate.py --json results.json`
> with the real models, then `python scripts/eval_gate.py results.json
> --update-baseline`, and commit `evals/baseline.json`.

## Docker

Two images, deliberately unequal:

| Image | Contains | Why |
|---|---|---|
| `codeai-api` | Python, git, CPU PyTorch, models on first use, the app | does all the work |
| `codeai-ui` | Python, Streamlit, httpx, the `ui/` folder | an HTTP client; no torch, no models, no database |

Practices in `docker/api.Dockerfile`:

- **multi-stage**: the builder has pip and wheels; the runtime receives only
  the finished virtualenv
- **dependencies before source**: editing code rebuilds one small layer, not
  the ten-minute `pip install`
- **CPU-only torch** installed first: the default wheel brings ~7 GB of CUDA
  libraries a CPU server never loads (see the verification notes below)
- **non-root** (uid 10001), owning only `/data` and `/models`
- `git` installed, because the crawler clones
- a `HEALTHCHECK` on liveness only, so a Qdrant outage does not get a
  healthy API restarted
- models download once into a volume, or are baked in with
  `--build-arg PRELOAD_MODELS=true`

Compose adds Qdrant (pinned to the client's version, 1.19.1), named volumes
for data, models and vectors, and start-up ordering on health: the API waits
for Qdrant to accept connections, the UI for the API's health check.

**How this was verified, and its limits.** The images were tested on a
restricted network without access to Docker Hub or the PyTorch CPU index:

- `docker compose config` validates the Compose file.
- A local Ubuntu base image was bootstrapped from the Ubuntu mirror, and
  both Dockerfiles were built on it with `--build-arg PYTHON_IMAGE=...`.
- The **UI image** built unchanged and ran: healthy by its own
  `HEALTHCHECK`, running as uid 10001, streaming chat from a live API, with
  neither `torch` nor `codeai` installed in it.
- The **API image**: every instruction of both stages ran. Exporting the
  image failed for lack of disk, because without the CPU index pip installs
  the CUDA build (~7 GB of libraries). A test-only variant that deletes
  those libraries after install (one extra line) was then
  built and run against a real Qdrant 1.19.1 server:
  healthy by its `HEALTHCHECK`; uid 10001 with read-only source; schema
  migrated inside the volume; `/health` stayed 200 in 2 ms with Qdrant frozen
  while `/ready` answered 503, with zero restarts; `docker stop` graceful in
  0.9 s, because `CMD` is in exec form and uvicorn is PID 1.
- A code change rebuilt in **0.6 s**: every layer up to and including the
  multi-gigabyte `pip install` came from cache.
- Not exercised: ingestion inside the container, which needs the embedding
  model from Hugging Face (not reachable on that network).

With normal internet access, `docker compose up --build` uses the official
`python:3.11-slim` and `qdrant/qdrant` images and the CPU wheel index. That
exact combination has not been tested yet.

## Known limits

The current design has these limits:

- **One process.** Job workers are threads in the API process, the queue is
  SQLite, the rate limiter is in memory. Scaling out means Postgres
  (`SKIP LOCKED`) and Redis first.
- **The call graph does not infer types.** `obj.method()` on a parameter is
  counted as unresolved rather than guessed.
- **Python only.** Tree-sitter supports other languages; the chunker and
  resolver are written for Python's grammar.
- **Streaming shows steps, not tokens**, because answers are verified
  before they are shown.
- **Retrieval figures with the real models** come from running the
  evaluation on a machine with model downloads; this repository's own
  measurements used the deterministic hash embedder.
