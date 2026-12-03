**English** | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

# BGE-M3 Retrieval Service (MCP + REST)

> A project from many months ago, now open-sourced here. If you have a fairly large engineering knowledge base, you might want to give this minimal little tool a try.

Runs [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) on a local GPU and provides **semantic search over code and documents**.
A single process serves both MCP and REST on port `11555`. It was built to fit on a 2 GB GTX 1050.

- **MCP** for agents: `http://127.0.0.1:11555/mcp` (streamable-http) or stdio
- **REST** for programs, including an OpenAI-compatible `/v1/embeddings`
- Dense (1024-d) + sparse lexical weights, hybrid search; works across Chinese, Japanese and English
- No external vector database: SQLite plus a flat fp16 vector file

Code comments, log messages and tool descriptions are in Chinese.

## Quick start

Developed on Windows 10 with Python 3.10. The Python code should run on Linux (`.venv/bin/python`), but that has not been tested.

```powershell
python -m venv .venv
# This torch build still supports Pascal cards such as the GTX 1050
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\download_model.py              # about 2.2 GB
.\.venv\Scripts\python.exe scripts\download_model.py --reranker   # optional cross-encoder

.\.venv\Scripts\python.exe -m src.server
```

No GPU: set `BGE_DEVICE=cpu`.

Optional autostart on Windows (scheduled task, restarted within 5 minutes if the process dies):

```powershell
powershell -ExecutionPolicy Bypass -File install_autostart.ps1
powershell -ExecutionPolicy Bypass -File install_autostart.ps1 -Status
powershell -ExecutionPolicy Bypass -File install_autostart.ps1 -Uninstall
```

## Index a project

The indexer only needs the Python standard library, so you can copy it to any machine.

```bash
python scripts/index_project.py --url http://127.0.0.1:11555 \
  --collection my-project --root /path/to/repo --ext .java .ts .py .sh

# Keeping documents in their own collection works well
python scripts/index_project.py --url http://127.0.0.1:11555 \
  --collection my-project-docs --root /path/to/repo/docs --ext .md
```

Syncing is idempotent: a file whose content is unchanged is skipped by its file hash without being chunked or tokenized; in a changed file only chunks whose text changed are re-encoded, while line numbers, headings and metadata are refreshed; removed files are pruned (`--no-prune` disables that). Inside a git repository, files are selected with `git ls-files`, so `.gitignore` is respected.

Files that look like they contain credentials are skipped. This is a pattern-based safety net, **not a guarantee**: check what you index.

## Use it from Claude Code

`.mcp.json` in your project root:

```json
{
  "mcpServers": {
    "bge-m3": { "type": "http", "url": "http://127.0.0.1:11555/mcp" }
  }
}
```

If the server has an API key, add `"headers": { "X-API-Key": "your-key" }`. Do not commit a real key; Claude Code's `headersHelper` can read it from a private file instead.

MCP tools: `list_collections`, `index_documents`, `search`, `get_document`, `delete_documents`, `embed_texts`, `store_status`.

## LAN access and security

The server listens on `127.0.0.1` only. To share it:

```powershell
$env:BGE_HOST = "0.0.0.0"
$env:BGE_API_KEY = "use-a-long-random-string"
.\start_server.ps1
```

The key comes from `BGE_API_KEY`, or else from a `.api-key` file in the repository root (git-ignored). When a key is set, **every HTTP entry point** requires `X-API-Key`: REST, `/health`, `/docs`, `/mcp` and the standalone `python -m src.mcp_server --http`. The server refuses to listen on a non-loopback address without a key unless you set `BGE_ALLOW_NO_AUTH=1`. Traffic is plain HTTP, so use it only on networks you trust, never on the public internet.

The scheduled task does not go through `start_server.ps1`, so give it the key through `.api-key` and set `BGE_HOST` as a user environment variable. Note that the readiness check in `install_autostart.ps1` calls `/health` without a key, so it reports a failure when a key is set. On Windows, also allow the port, limited to your subnet:

```powershell
New-NetFirewallRule -DisplayName "BGE-M3" -Direction Inbound -Protocol TCP `
  -LocalPort 11555 -Action Allow -RemoteAddress LocalSubnet
```

## How results are addressed

`uid = {collection}::{doc_id}#{chunk_index}`

| Field | Purpose |
|---|---|
| `collection` | isolates projects |
| `doc_id` | relative path: stable, readable, directly openable |
| `metadata` | filtering, e.g. `{"kind":"service","ext":".java"}` |

Narrow a search with `collection`, then `doc_id_prefix`, then `where`. Hits carry coordinates (`path:start-end` plus a heading or symbol name), so an agent can open the original file.

## Chunking

| Type | Strategy | Fallback |
|---|---|---|
| Java / TS / TSX / JS / shell / Rust | tree-sitter AST | regex |
| WGSL | top-level declarations | |
| Python | standard `ast` | tree-sitter, then regex |
| Markdown | heading hierarchy | |
| SQL / YAML / properties | structural boundaries | |
| Other | paragraphs | |

Lessons learned: very long single lines must be split inside the line; do not merge fragments across headings; keep doc comments with their symbol; drop import-only file headers; never cut a code fence.

## REST API

| Method | Path | Purpose |
|---|---|---|
| POST | `/search` | search |
| POST | `/index` | write documents |
| GET | `/sync/token` | revision token for safe pruning |
| POST | `/prune` | remove documents that no longer exist |
| GET | `/collections` | list collections |
| GET | `/collections/{c}/doc_ids` | list document IDs |
| GET | `/collections/{c}/documents/{doc_id}` | fetch a whole document |
| DELETE | `/collections/{c}` | delete by `doc_ids` or `doc_id_prefix`; the whole collection only with `all=true` |
| POST | `/embed`, `/v1/embeddings` | vectors only |
| GET | `/health`, `/stats`, `/docs` | status and Swagger |

## Running on 2 GB of VRAM

- fp32 weights (2.3 GB) do not fit, so fp16 is required. Cosine difference from fp32 was within 0.001.
- Run a **single process**. Two copies of the model spill into system memory under WDDM: no out-of-memory error, just several times slower.
- Forward passes and writes are serialized, so concurrent requests queue instead of exhausting memory. Search queries get priority over indexing.
- CPU threads are capped (`BGE_CPU_THREADS`) to keep committed memory low.
- Search is a brute-force dot product over vectors kept in RAM. It is fast up to around 100k vectors; beyond that you want an ANN index.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `BGE_HOST` / `BGE_PORT` | `127.0.0.1` / `11555` | listen address |
| `BGE_API_KEY` | empty | required `X-API-Key` header; falls back to `.api-key` |
| `BGE_API_KEY_FILE` | `.api-key` | location of that file |
| `BGE_CPU_THREADS` | `2` | BLAS and torch CPU threads, `0` for no limit |
| `BGE_ALLOW_NO_AUTH` | empty | `1` allows non-loopback without a key |
| `BGE_DEVICE` / `BGE_DTYPE` | `auto` / `fp16` | `cpu` falls back to fp32 |
| `BGE_MAX_LENGTH` | `512` | max tokens per chunk |
| `BGE_BATCH_SIZE` / `BGE_TOKEN_BUDGET` | `8` / `8192` | VRAM control |
| `BGE_DATA_DIR` | `data/` | vector store location |
| `BGE_MAX_BODY_MB` / `BGE_MAX_TEXTS` | `32` / `512` | request limits |
| `BGE_RERANK_DEVICE` | `cuda` | set `cpu` if VRAM is tight |

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests --ignore=tests\test_incremental.py

# The rest needs a running server without a key; use this repository as the demo corpus
.\.venv\Scripts\python.exe scripts\index_project.py --url http://127.0.0.1:11555 --collection bge-m3-demo --root . --ext .py
.\.venv\Scripts\python.exe tests\run_eval.py      # hit@1 / hit@3 / MRR
$env:BGE_LIVE_TESTS = "1"; .\.venv\Scripts\python.exe -m pytest tests\test_response_shape.py
```

Replace [tests/eval_cases.json](tests/eval_cases.json) with questions about your own project, and measure every retrieval change before keeping it.

## License

[MIT](LICENSE). Model weights are not included; they are covered by their own licenses on Hugging Face.
