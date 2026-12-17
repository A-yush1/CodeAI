# How to run CodeAI

The first version was tested from a clean folder with Python 3.11, 3.12, 3.13 and 3.14, including the
API, the job queue, chat, streaming chat, the UI and the offline demos. The test suite has grown
since, to 207 tests: 203 run offline, and 4 need a real Qdrant server. Python 3.11 is the version CI
uses. Real-model mode needs internet (Hugging Face for the models, Groq for answers).

## 1. What you need

- Python 3.11 or newer (3.11 recommended, the version CI and Docker use)
- git (to clone GitHub repositories; local folders work without it)
- Internet for the first install
- Optional: Docker Desktop (for the all-in-one `docker compose` way)
- Optional: a free Groq API key from https://console.groq.com (only for real answers)

## 2. Install (once)

Run these from the folder that contains `requirements.txt`.

Windows (PowerShell):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
python scripts\setup_env.py
```

`py -3.11` needs Python 3.11 installed; with another version use `py -3.12`, `py -3.13` and so on.
If PowerShell refuses to run `Activate.ps1`, run this once and try again:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

macOS / Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
python scripts/setup_env.py
```

The CPU build of torch is installed first on purpose: the default build downloads about 2.5 GB
of GPU libraries that CodeAI never uses. `setup_env.py` must end with "Environment ready".

## 3. Check it

```bash
pytest
```

Expected: `203 passed, 4 skipped`. The 4 skipped tests need a Qdrant server (section 7). Most of the
time goes into the UI tests; the whole run takes one to two minutes on a laptop.

## 4. Run it offline (no API key, no model download)

Terminal 1, the API:

```bash
python scripts/serve.py --fake --memory --echo
```

Terminal 2 (activate `.venv` again first), the UI:

```bash
streamlit run ui/app.py
```

- UI: http://localhost:8501
- API docs (try every endpoint in the browser): http://localhost:8000/docs

In the UI, add a repository: a GitHub URL such as `https://github.com/psf/requests`, or a local
folder path such as the full path of `tests/fixtures/sample_repo`. Wait until it shows as ready,
then ask questions on the Ask page.

`--fake` uses a word-hashing stand-in for the embedding model and `--echo` answers by quoting the
search results, so answers are mechanical. That is expected: this mode proves the whole system
works without keys. Always use `--fake` together with `--memory`.

## 5. Run it for real (real models, real answers)

1. Put your Groq key in `.env`: `GROQ_API_KEY=gsk_...`. Leave `GITHUB_TOKEN` empty unless you
   paste a real GitHub token (a fake value makes GitHub refuse clones).
2. Start the API with embedded Qdrant:

   ```bash
   python scripts/serve.py --memory
   ```

   The first request that needs them downloads the embedding model and the reranker
   (about 220 MB, once).
3. Start the UI as in section 4.

`--memory` keeps vectors in RAM. After a restart, add the repository again; CodeAI sees the vectors
are gone and rebuilds them. For vectors that survive restarts, run a Qdrant server
(section 7) and start the API with `python scripts/serve.py` (no flags).

## 6. Run everything with Docker (Qdrant + API + UI)

```bash
copy .env.example .env        # macOS/Linux: cp .env.example .env   (then add GROQ_API_KEY)
docker compose up --build
```

UI http://localhost:8501, API http://localhost:8000/docs, Qdrant http://localhost:6333/dashboard.
The first build takes several minutes. (The Compose file was validated; the images could not be
pulled in the environment where this guide was tested, so this path was not run end to end.)

## 7. Optional: a Qdrant server, and the 4 server tests

```bash
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant:v1.19.1
```

Then run the 4 server tests too (Windows PowerShell: `$env:CODEAI_TEST_QDRANT_URL="http://localhost:6333"; pytest`):

```bash
CODEAI_TEST_QDRANT_URL=http://localhost:6333 pytest
```

Expected: `207 passed`.

## 8. Demo scripts

Offline (no key, no download):

```bash
python scripts/demo_ingest.py                                # chunk this repository
python scripts/demo_ingest.py https://github.com/psf/requests
python scripts/demo_index.py . --fake --memory               # index and search
python scripts/demo_search.py . --fake --memory              # vector vs BM25 vs hybrid
python scripts/demo_graph.py .                               # call graph
python scripts/demo_graph.py . codeai.retrieval.fusion.reciprocal_rank_fusion
python scripts/demo_pipeline.py . --fake --memory            # the full ingestion pipeline
python scripts/demo_llm.py                                   # retries and the circuit breaker
python scripts/demo_agent.py . --scripted --fake --memory    # the agent loop
python scripts/demo_review.py --diff tests/fixtures/sample.diff --repo tests/fixtures/sample_repo --scripted --no-index
python scripts/demo_review.py --diff tests/fixtures/sample.diff --repo tests/fixtures/sample_repo --scripted --no-index --benchmark
python scripts/evaluate.py --fake --memory --no-rerank       # the evaluation harness, wiring only
```

With real models (internet, and `GROQ_API_KEY` for `--live`):

```bash
python scripts/demo_search.py https://github.com/psf/requests --memory
python scripts/demo_agent.py https://github.com/psf/requests --live --memory
python scripts/evaluate.py --memory         # the 30 golden questions on psf/requests, 4 configurations
```

## 9. If something goes wrong

| Message | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'codeai'` | Activate `.venv`, then run `python scripts/setup_env.py` again |
| `git clone failed ... could not read Username` | `GITHUB_TOKEN` in `.env` holds a fake value: make it empty |
| `Connection refused` to `localhost:6333` | Add `--memory`, or start Qdrant (section 7) |
| Groq `401` / invalid API key | Put a real key in `.env` (`GROQ_API_KEY=gsk_...`) and restart the API |
| Model download fails | Check internet access to huggingface.co, or use `--fake --memory` |
| Port 8000 or 8501 already in use | `python scripts/serve.py --fake --memory --echo --port 8080`, then set the API URL on the UI's Settings page |
| `test_models_and_migrations_agree` fails with `DOUBLE()` against `Float()` | SQLAlchemy is older than 2.1: `pip install -U sqlalchemy` |
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
