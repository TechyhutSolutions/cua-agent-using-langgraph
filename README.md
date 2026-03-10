# Simple LangGraph + OpenAI CUA Agent

This is a minimal Computer Use Assistant (CUA-style) agent built with:

- LangGraph
- OpenAI (via `langchain-openai`)

It can do basic tasks:

- Get current time
- List directories
- Read files
- Write files
- Run a small allowlisted set of shell commands
- Search the web
- Control a browser (open/click/type/press/read/screenshot/close)

## 1) Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
playwright install chromium
```

Create `.env`:

```env
OPENAI_API_KEY=your_key_here
```

## 2) Run methods

### A) CLI mode

Start interactive chat in your terminal:

```powershell
python cua_agent.py
```

Run one command and exit:

```powershell
python cua_agent.py --task "List files in this folder"
```

### B) Web mode (HTML/CSS/JS chat UI)

Start the local web server:

```powershell
python cua_agent.py --serve --host 127.0.0.1 --port 8000
```

Open:

`http://127.0.0.1:8000`

## 3) Model selection

```powershell
python cua_agent.py --model gpt-4o-mini
```

## Notes

- File tools are restricted to this workspace folder.
- Command tool is intentionally limited for safety.
- Browser tools use Playwright and keep one session alive while the process runs.
- Search tool uses DuckDuckGo HTML search results.
- Memory is thread-scoped during runtime via `--thread-id`.
- Web mode serves files from `web/` and exposes `POST /api/chat`.
