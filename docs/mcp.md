# MCP server

`python -m app.mcp_server` exposes the indexed repositories to any [Model Context Protocol](https://modelcontextprotocol.io) client — Claude Code, Cursor, Claude Desktop — over stdio. The agent gets the same hybrid retrieval the site uses (Hit@12 95.4% on the Sherlock benchmark) and results that carry paths, line ranges and permalinks to the indexed commit. [Server](../app/mcp_server.py) · [Tests](../tests/test_mcp_server.py)

## Connect

The server reads the same settings as the rest of the app (`.env` or environment). It needs a migrated database with at least one **ready** repository, `EMBEDDING_API_KEY` for search and `LLM_API_KEY` for `ask`.

```powershell
claude mcp add codebase `
  -e DATABASE_URL=postgresql+psycopg://pr1:pr1@localhost:5433/pr1 `
  -e MCP_USER_ID=<your user id> `
  -- C:\path\to\pr1\.venv\Scripts\python.exe -m app.mcp_server
```

Run it from the repository root (or set `PYTHONPATH` to it). `MCP_USER_ID` chooses whose repositories are exposed; it may be left out while the database has a single user. For other clients, the same command goes into their `mcpServers` JSON.

## Tools

| Tool | What it returns | Model calls |
|---|---|---|
| `list_repositories` | Ready repositories: name, id, commit, file and chunk counts | — |
| `search_code(query, repository?, limit=12)` | Hybrid vector + full-text search, the spans the answer model would see, best fused rank first | 1 embedding |
| `find_symbol(name, repository?)` | Chunks that define a function, class or method with exactly this name | — |
| `read_lines(path, start_line, end_line, repository?)` | Indexed text that covers a line range of one file | — |
| `ask(question, repository?)` | The full answer path: retrieval, cited answer, claim check | 1 embedding + 1–2 LLM |

`repository` is `owner/repo`, a GitHub URL or an id; it can be omitted when one repository is indexed. Every snippet has `path`, `start_line`, `end_line`, `symbol` and, for GitHub sources, a `permalink`; text is capped at `MCP_MAX_SNIPPET_CHARS` (4,000) per snippet.

## Boundaries

- **Read-only.** The four search tools are annotated `readOnlyHint`. `search_code` runs `retrieve()` inside a savepoint that is rolled back, so a search leaves no rows. `ask` stores its query with `origin = 'mcp'`: it shows up in traces and stats but never in the site's chat history.
- **One user, indexed files only.** Every tool resolves the repository among `MCP_USER_ID`'s ready repositories. `read_lines` goes through the agent's own [tool policy](../app/agent_tools.py): relative path, no `..`, no drive letters, must be an indexed file, at most `AGENT_READ_MAX_LINES` lines.
- **Errors are tool errors.** Bad arguments, unknown repositories and provider failures come back as MCP tool errors with a short reason, never a stack trace.

## Recorded session

Claude Code 2.1, headless, started in an **empty directory** with only this server configured, so it could not read the source itself:

```text
claude -p "In the indexed sherlock-project/sherlock repository: how does Sherlock decide whether a username
exists on a site? Use the codebase tools, read the relevant code, and cite file paths with line ranges." \
  --mcp-config mcp.json --strict-mcp-config \
  --allowedTools "mcp__codebase__list_repositories,mcp__codebase__search_code,mcp__codebase__find_symbol,mcp__codebase__read_lines"
```

![Replay of this session](screenshots/mcp-demo.gif)

The animation is rendered from the session's stream-json log; tool calls, results and answer text are unchanged, the pacing is not real time and the answer is shortened to its key section.

Tool calls it made (5 turns, 24 s):

1. `search_code({"query": "errorType status_code message response_url claimed available", "repository": "sherlock-project/sherlock"})` → 12 snippets
2. `find_symbol({"name": "get_response"})` → `sherlock_project/sherlock.py:112-142`
3. `find_symbol({"name": "QueryStatus"})` → `sherlock_project/result.py:8-28`

Its answer, verbatim:

Sherlock doesn't hold any site-specific logic in its code. Every site is described in `sherlock_project/resources/data.json`, and one generic loop in `sherlock_project/sherlock.py` reads each entry's **`errorType`** to decide which test to apply to the HTTP response. (Line numbers are from indexed commit `e40a45e`.)

#### 1. Per-site config (`data.json` + schema)

`sherlock_project/resources/data.schema.json:13-65` defines what an entry can contain:
- `url`, `urlMain`, `errorType` and `username_claimed` are required (`:13`).
- `errorType` is one of `"message"`, `"status_code"` or `"response_url"`, or a list of them (`:37-51`).
- `errorMsg` (a string or list of strings), `errorCode` (an int or list), `errorUrl`, and the optional `urlProbe`, `regexCheck`, `request_method`, `request_payload` and `headers`.
- The schema requires `errorMsg` when `errorType` includes `message`, and `errorUrl` when it includes `response_url` (`:108-142`).

Examples in `sherlock_project/resources/data.json`:
- `chaos.social` uses `status_code` (`:2872-2877`).
- `dailykos` uses `message` with `errorMsg` and a separate `urlProbe` API endpoint (`:2890-2897`).
- `devRant` uses `response_url` (`:2905-2911`).

#### 2. Building the request (`sherlock.py:242-335`)

- **Profile URL:** `{}` in `url` is replaced with the username, with spaces encoded as `%20` (`:248`).
- **Regex check:** if the site has a `regexCheck` and the username doesn't match it, no request is sent. The result is `QueryStatus.ILLEGAL` (`:251-260`).
- **Probe URL:** if the site defines `urlProbe`, that URL is requested instead of the public profile URL (`:285-291`).
- **HTTP method:** an explicit `request_method` is used if given (`:270-280`). Otherwise `status_code` sites get a cheap `HEAD` request, since no body is needed, and everything else gets `GET` (`:293-302`).
- **Redirects:** turned off for `response_url` sites "so we can capture the http status from the original URL request", and allowed for all others (`:304-312`).
- **Concurrency:** requests are sent asynchronously and the futures are stored in `net_info["request_future"]` (`:314-335`).

#### 3. Collecting the response (`sherlock.py:112-142`, `:358-361`)

`get_response()` waits on each future and catches `HTTPError`, `ProxyError`, `ConnectionError`, `Timeout`, other `RequestException`s and `UnicodeError`. It returns `(response, error_context, exception_text)`, and `error_context` is `None` on success.

#### 4. The decision (`sherlock.py:379-453`)

The status starts as `QueryStatus.UNKNOWN` (`:379`), then the checks run in this order:

1. **Request failed** (`error_text` is set): the status stays `UNKNOWN` and the error is kept as context (`:395-396`).
2. **WAF block page:** the body is compared against hard-coded Cloudflare, AWS CloudFront and PerimeterX snippets (`:387-392`). A match gives `QueryStatus.WAF` (`:398-399`).
3. **Unrecognised `errorType`:** the status is `UNKNOWN` with an error message (`:402-404`).
4. **`message`** (`:406-429`): looks for `errorMsg` in `r.text`. If any of the strings appears, the "not found" page was returned and the result is **AVAILABLE**. If none appear, the result is **CLAIMED**.
5. **`status_code`** (`:431-442`): runs only if the result isn't already AVAILABLE. It starts at CLAIMED. If the response code is in the site's `errorCode` list (one int is turned into a list), the result is **AVAILABLE**. It is also **AVAILABLE** for any code outside 200–299.
6. **`response_url`** (`:444-453`): also skipped if the result is already AVAILABLE. Redirects are off, so a 2xx response means the profile URL served a page directly: **CLAIMED**. Anything else, typically a 3xx redirect to the site's error page, means **AVAILABLE**.

A site can list several `errorType`s. They run in the order above, and any one of them can mark the username AVAILABLE; the later checks then skip. So the username is reported as existing only if every listed check agrees.

The verdict is wrapped in a `QueryResult` and passed to the notifier (`:484-492`). The possible statuses are defined in `sherlock_project/result.py:8-17`:

| Status | Meaning |
|---|---|
| `CLAIMED` | Username detected |
| `AVAILABLE` | Username not detected |
| `UNKNOWN` | An error occurred while checking |
| `ILLEGAL` | Username not allowed on this site |
| `WAF` | Request blocked by a firewall |

#### Two quirks in the code

- **`errorUrl` is never compared.** The schema requires it for `response_url` sites, but the decision logic only checks for a 2xx status with redirects off (`:445-453`). The actual redirect target doesn't matter.
- **List-valued `errorType` changes the request.** The HEAD and no-redirect choices test `net_info["errorType"] == "status_code"` / `== "response_url"` as plain strings (`:294`, `:304`). A site whose `errorType` is a list therefore always gets a `GET` with redirects allowed. That weakens the `response_url` check: the site's redirect is followed, so the final status is usually 2xx.
