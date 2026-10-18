# code assistant

The program downloads a GitHub repository (or takes a documentation file / `.zip`),
keeps the code and documentation, hides secrets, splits files into chunks,
and answers questions about that repository.

The site is a chat. Repositories are listed on the left, and the conversation
with the selected one is on the right. The next question is sent to the model
together with the history of that conversation. The GitHub sign-in button is
at the top right. Evaluation, also on the left, asks the existing question set
about the selected repository once that repository is indexed and embedded.

## Layout

```
docs/              requirements, plan, and how the system is built, in one folder
app/
  settings.py      limits and the database address
  db.py            tables
  providers.py     two models: numbers for search, and the answer text
  prepare.py       download a repository, cut it into chunks, store them
  ask.py           two searches, the answer, and the chat history
  site.py          the Streamlit site
  web.py           HTTP API
  eval.py          quality check
  golden.yaml      the fixed question set
tests/             automated checks
migrations/        table updates. Settings are in alembic.ini
docker-compose.yml database, indexing, and the site
Dockerfile         image for the site and indexing
main.py            a one-off look at a repository, without the database or the site
```

## Install (once)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run with Docker

Copy the settings template and fill in your keys. `.env` is not committed.

```powershell
copy .env.example .env
docker compose up -d --build
```

Site: [http://localhost:8501](http://localhost:8501).

In the GitHub OAuth app, add `http://localhost:8501/auth/callback` to the callback list.
`.env` needs `GITHUB_OAUTH_CLIENT_ID`, `GITHUB_OAUTH_CLIENT_SECRET`,
`EMBEDDING_API_KEY`, `LLM_API_KEY`, and your own `SESSION_SECRET`.

From outside the container the database is on port 5433 (port 5432 is usually
taken by a local PostgreSQL install). User, password, and database: `pr1`.

Stop: `docker compose down`.

## Run without the Docker site

The database is still required (`docker compose up -d postgres`):

```powershell
python main.py https://github.com/pallets/itsdangerous
python main.py docs\01-product.md
python -m app.prepare
streamlit run streamlit_app.py
```

`python -m app.prepare` takes jobs from the database and indexes them. Stop: Ctrl+C.
The default answer model is `gpt-6-luna`.

Quality check: `python -m app.eval run`. Evidence-filter threshold: `python -m app.eval calibrate`.

## Checks

```powershell
pytest
ruff check
ruff format --check
```

## Settings in `.env`

The template is `.env.example`. Fill in the empty keys. For local
`http://localhost:8501` it already sets `APP_BASE_URL` and `SESSION_HTTPS_ONLY=false`.

The other limits can be left unset: the defaults are in `app/settings.py`.
Any setting there can be overridden by a line in `.env`, for example
`SCAN_MAX_FILES=100000`.
