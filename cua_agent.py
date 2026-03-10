from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import subprocess
import threading
from concurrent.futures import Future
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Queue
from urllib.parse import parse_qs, quote_plus, unquote, urlparse
from urllib.request import Request, urlopen

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from playwright.sync_api import Browser, BrowserContext, Page, Playwright, sync_playwright

WORKSPACE_ROOT = Path(__file__).resolve().parent
WEB_ROOT = WORKSPACE_ROOT / "web"
MAX_FILE_CHARS = 8000
MAX_CMD_OUTPUT_CHARS = 4000
MAX_PAGE_TEXT_CHARS = 6000
MAX_SEARCH_RESULTS = 10
ALLOWED_COMMAND_PREFIXES = [
    "echo",
    "dir",
    "where",
    "python --version",
    "pip --version",
]


def _resolve_safe_path(path: str) -> Path:
    candidate = (WORKSPACE_ROOT / path).resolve()
    if WORKSPACE_ROOT not in [candidate, *candidate.parents]:
        raise ValueError("Path is outside workspace.")
    return candidate


def _strip_html(text: str) -> str:
    without_tags = re.sub(r"<[^>]+>", "", text)
    collapsed = re.sub(r"\s+", " ", without_tags).strip()
    return collapsed


def _decode_search_link(link: str) -> str:
    if link.startswith("//"):
        link = "https:" + link
    parsed = urlparse(link)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        params = parse_qs(parsed.query)
        target = params.get("uddg", [None])[0]
        if target:
            return unquote(target)
    return link


class BrowserSession:
    def __init__(self) -> None:
        self._control_lock = threading.Lock()
        self._worker_thread: threading.Thread | None = None
        self._queue: Queue[tuple] = Queue()
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._headed = False

    def _start_worker(self) -> None:
        with self._control_lock:
            if self._worker_thread and self._worker_thread.is_alive():
                return
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name="browser-session-worker",
                daemon=True,
            )
            self._worker_thread.start()

    def _worker_loop(self) -> None:
        while True:
            fn, args, kwargs, result = self._queue.get()
            try:
                value = fn(*args, **kwargs)
                result.set_result(value)
            except Exception as exc:
                result.set_exception(exc)
            finally:
                self._queue.task_done()

    def _run(self, fn, *args, **kwargs):
        self._start_worker()
        result: Future = Future()
        self._queue.put((fn, args, kwargs, result))
        return result.result()

    def _start(self, headed: bool = False) -> None:
        if self._playwright is not None:
            return
        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(headless=not headed)
        self._context = self._browser.new_context()
        self._page = self._context.new_page()
        self._headed = headed

    def _safe_close_components(self) -> None:
        if self._page is not None:
            try:
                self._page.close()
            except Exception:
                pass
            self._page = None
        if self._context is not None:
            try:
                self._context.close()
            except Exception:
                pass
            self._context = None
        if self._browser is not None:
            try:
                self._browser.close()
            except Exception:
                pass
            self._browser = None
        if self._playwright is not None:
            try:
                self._playwright.stop()
            except Exception:
                pass
            self._playwright = None
        self._headed = False

    def _ensure_page(self, headed: bool = False) -> Page:
        if self._playwright is None:
            self._start(headed=headed)
        elif headed and not self._headed:
            self._safe_close_components()
            self._start(headed=True)
        if self._page is None:
            raise RuntimeError("Browser page is not initialized.")
        return self._page

    def _goto(self, url: str, headed: bool = False) -> str:
        page = self._ensure_page(headed=headed)
        normalized = url.strip()
        if not normalized.startswith(("http://", "https://")):
            normalized = "https://" + normalized
        page.goto(normalized, wait_until="domcontentloaded", timeout=20_000)
        title = page.title().strip() or "(no title)"
        return f"Opened {page.url}\nTitle: {title}\nHeaded: {self._headed}"

    def goto(self, url: str, headed: bool = False) -> str:
        return self._run(self._goto, url, headed=headed)

    def _click(self, selector: str) -> str:
        page = self._ensure_page()
        page.click(selector, timeout=15_000)
        return f"Clicked: {selector}"

    def click(self, selector: str) -> str:
        return self._run(self._click, selector)

    def _type(self, selector: str, text: str, clear_first: bool = True) -> str:
        page = self._ensure_page()
        if clear_first:
            page.fill(selector, text, timeout=15_000)
        else:
            page.type(selector, text, timeout=15_000)
        return f"Typed into {selector}: {len(text)} chars"

    def type(self, selector: str, text: str, clear_first: bool = True) -> str:
        return self._run(self._type, selector, text, clear_first=clear_first)

    def _press(self, key: str) -> str:
        page = self._ensure_page()
        page.keyboard.press(key)
        return f"Pressed key: {key}"

    def press(self, key: str) -> str:
        return self._run(self._press, key)

    def _page_text(self, max_chars: int = MAX_PAGE_TEXT_CHARS) -> str:
        page = self._ensure_page()
        text = page.inner_text("body")
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if len(text) > max_chars:
            text = text[:max_chars] + "\n...[truncated]..."
        title = page.title().strip() or "(no title)"
        return f"URL: {page.url}\nTitle: {title}\n\n{text}"

    def page_text(self, max_chars: int = MAX_PAGE_TEXT_CHARS) -> str:
        return self._run(self._page_text, max_chars=max_chars)

    def _screenshot(self, path: str) -> str:
        page = self._ensure_page()
        target = _resolve_safe_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(target), full_page=True)
        return f"Saved screenshot to {target.relative_to(WORKSPACE_ROOT)}"

    def screenshot(self, path: str) -> str:
        return self._run(self._screenshot, path)

    def _close(self) -> str:
        self._safe_close_components()
        return "Browser session closed."

    def close(self) -> str:
        if self._worker_thread is None and self._playwright is None:
            return "Browser session closed."
        return self._run(self._close)


BROWSER = BrowserSession()


@tool
def get_current_time() -> str:
    """Get the current UTC time in ISO format."""
    return datetime.now(timezone.utc).isoformat()


@tool
def list_directory(path: str = ".") -> str:
    """List files and folders in a workspace-relative directory."""
    target = _resolve_safe_path(path)
    if not target.exists():
        return f"Path does not exist: {path}"
    if not target.is_dir():
        return f"Not a directory: {path}"

    entries = sorted(
        [f"{'[DIR]' if p.is_dir() else '[FILE]'} {p.name}" for p in target.iterdir()]
    )
    if not entries:
        return "(empty directory)"
    return "\n".join(entries[:200])


@tool
def read_text_file(path: str) -> str:
    """Read a UTF-8 text file from the workspace."""
    target = _resolve_safe_path(path)
    if not target.exists():
        return f"File does not exist: {path}"
    if target.is_dir():
        return f"Path is a directory, not a file: {path}"

    text = target.read_text(encoding="utf-8")
    if len(text) > MAX_FILE_CHARS:
        text = text[:MAX_FILE_CHARS] + "\n...[truncated]..."
    return text


@tool
def write_text_file(path: str, content: str) -> str:
    """Write UTF-8 text content to a workspace file (creates parent folders if needed)."""
    target = _resolve_safe_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} chars to {target.relative_to(WORKSPACE_ROOT)}"


@tool
def run_basic_command(command: str) -> str:
    """Run a limited set of safe shell commands (echo, dir, where, python --version, pip --version)."""
    normalized = command.strip().lower()
    if not any(normalized.startswith(prefix) for prefix in ALLOWED_COMMAND_PREFIXES):
        return (
            "Command blocked for safety. Allowed prefixes: "
            + ", ".join(ALLOWED_COMMAND_PREFIXES)
        )

    completed = subprocess.run(
        command,
        shell=True,
        cwd=WORKSPACE_ROOT,
        text=True,
        capture_output=True,
    )
    output = (completed.stdout or "") + (completed.stderr or "")
    output = output.strip()
    if len(output) > MAX_CMD_OUTPUT_CHARS:
        output = output[:MAX_CMD_OUTPUT_CHARS] + "\n...[truncated]..."
    return f"exit_code={completed.returncode}\n{output or '(no output)'}"


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """Search the web and return top results with titles and URLs."""
    q = query.strip()
    if not q:
        return "Query cannot be empty."
    max_results = max(1, min(max_results, MAX_SEARCH_RESULTS))

    url = f"https://duckduckgo.com/html/?q={quote_plus(q)}"
    req = Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/122.0.0.0 Safari/537.36"
            )
        },
    )

    try:
        with urlopen(req, timeout=20) as response:
            body = response.read().decode("utf-8", errors="replace")
    except Exception as exc:
        return f"Search failed: {exc}"

    matches = re.findall(
        r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        body,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not matches:
        return f'No search results found for "{q}".'

    lines = [f'Search results for "{q}":']
    seen_urls: set[str] = set()
    added = 0
    for href, raw_title in matches:
        decoded_url = _decode_search_link(href)
        if decoded_url in seen_urls:
            continue
        seen_urls.add(decoded_url)
        title = _strip_html(raw_title)
        if not title:
            continue
        added += 1
        lines.append(f"{added}. {title}")
        lines.append(f"   {decoded_url}")
        if added >= max_results:
            break

    if added == 0:
        return f'No usable search results found for "{q}".'
    return "\n".join(lines)


@tool
def browser_open(url: str, headed: bool = False) -> str:
    """Open a URL in a controlled browser session."""
    try:
        return BROWSER.goto(url, headed=headed)
    except Exception as exc:
        return f"Browser open failed: {exc}"


@tool
def browser_click(selector: str) -> str:
    """Click an element on the current page using a CSS selector."""
    try:
        return BROWSER.click(selector)
    except Exception as exc:
        return f"Browser click failed: {exc}"


@tool
def browser_type(selector: str, text: str, clear_first: bool = True) -> str:
    """Type text into a field using a CSS selector."""
    try:
        return BROWSER.type(selector, text, clear_first=clear_first)
    except Exception as exc:
        return f"Browser type failed: {exc}"


@tool
def browser_press(key: str) -> str:
    """Press a keyboard key on the current browser page (e.g. Enter, Tab, Escape)."""
    try:
        return BROWSER.press(key)
    except Exception as exc:
        return f"Browser press failed: {exc}"


@tool
def browser_read_page(max_chars: int = MAX_PAGE_TEXT_CHARS) -> str:
    """Read visible body text from the current browser page."""
    try:
        limit = max(500, min(max_chars, 20_000))
        return BROWSER.page_text(max_chars=limit)
    except Exception as exc:
        return f"Browser read failed: {exc}"


@tool
def browser_screenshot(path: str = "output/playwright/page.png") -> str:
    """Take a full-page screenshot and save it inside the workspace."""
    try:
        return BROWSER.screenshot(path)
    except Exception as exc:
        return f"Browser screenshot failed: {exc}"


@tool
def browser_close() -> str:
    """Close the current controlled browser session."""
    try:
        return BROWSER.close()
    except Exception as exc:
        return f"Browser close failed: {exc}"


def build_agent(model: str):
    llm = ChatOpenAI(model=model, temperature=0)
    tools = [
        get_current_time,
        list_directory,
        read_text_file,
        write_text_file,
        run_basic_command,
        web_search,
        browser_open,
        browser_click,
        browser_type,
        browser_press,
        browser_read_page,
        browser_screenshot,
        browser_close,
    ]
    return create_react_agent(
        model=llm,
        tools=tools,
        checkpointer=MemorySaver(),
        prompt=(
            "You are a simple CUA (Computer Use Assistant). "
            "Use tools for file, command, web search, and browser-control tasks. "
            "For web tasks: prefer web_search to discover sources, then use browser tools "
            "to open pages, interact with selectors, and read/screenshot content. "
            "Always explain what you did in a short, clear way."
        ),
    )


def run_once(graph, task: str, thread_id: str = "demo-thread") -> str:
    try:
        result = graph.invoke(
            {"messages": [{"role": "user", "content": task}]},
            config={"configurable": {"thread_id": thread_id}},
        )
    except Exception as exc:
        return f"Agent execution failed: {exc}"
    return result["messages"][-1].content


def interactive_chat(graph, thread_id: str = "demo-thread"):
    print("Simple CUA agent. Type 'exit' to quit.")
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue

        answer = run_once(graph, user_input, thread_id=thread_id)
        print(f"\nAgent: {answer}")


def _sanitize_thread_id(thread_id: str, fallback: str) -> str:
    value = (thread_id or "").strip()
    if not value:
        return fallback
    safe = re.sub(r"[^a-zA-Z0-9._-]", "-", value)
    safe = safe[:80]
    return safe or fallback


def _safe_web_file(path: str) -> Path | None:
    cleaned = unquote(path or "/")
    cleaned = cleaned.split("?", 1)[0]
    if cleaned in {"", "/"}:
        target = (WEB_ROOT / "index.html").resolve()
    else:
        target = (WEB_ROOT / cleaned.lstrip("/")).resolve()
    if WEB_ROOT not in [target, *target.parents]:
        return None
    return target


class WebChatHandler(BaseHTTPRequestHandler):
    graph = None
    default_thread_id = "web-thread"
    run_lock = threading.Lock()

    def _json(self, status_code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError:
            length = 0
        if length <= 0:
            return {}
        data = self.rfile.read(length)
        try:
            parsed = json.loads(data.decode("utf-8"))
        except Exception:
            return {}
        return parsed if isinstance(parsed, dict) else {}

    def _serve_static(self, request_path: str) -> None:
        target = _safe_web_file(request_path)
        if target is None or not target.exists() or target.is_dir():
            self.send_error(404, "Not found")
            return
        mime, _ = mimetypes.guess_type(str(target))
        content_type = mime or "application/octet-stream"
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/health":
            self._json(200, {"ok": True})
            return
        self._serve_static(path)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path != "/api/chat":
            self.send_error(404, "Not found")
            return

        payload = self._read_json_body()
        message = str(payload.get("message", "")).strip()
        thread_id = _sanitize_thread_id(
            str(payload.get("thread_id", "")), self.default_thread_id
        )
        if not message:
            self._json(400, {"error": "Message cannot be empty."})
            return

        try:
            # Serialize graph execution to keep one agent state mutation at a time.
            with self.run_lock:
                reply = run_once(self.graph, message, thread_id=thread_id)
        except Exception as exc:
            self._json(500, {"error": f"Agent execution failed: {exc}"})
            return

        self._json(200, {"reply": str(reply), "thread_id": thread_id})

    def log_message(self, format: str, *args) -> None:
        # Keep server output clean.
        return


def serve_web_chat(
    graph,
    host: str = "127.0.0.1",
    port: int = 8000,
    thread_id: str = "web-thread",
) -> None:
    if not WEB_ROOT.exists():
        raise SystemExit(f"Web folder not found: {WEB_ROOT}")

    WebChatHandler.graph = graph
    WebChatHandler.default_thread_id = _sanitize_thread_id(thread_id, "web-thread")
    server = ThreadingHTTPServer((host, port), WebChatHandler)
    print(f"Web chatbot running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping web server...")
    finally:
        server.server_close()


def main():
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set. Add it to environment or .env file.")

    parser = argparse.ArgumentParser(
        description="Simple LangGraph + OpenAI CUA agent."
    )
    parser.add_argument(
        "--model", default="gpt-5-mini", help="OpenAI model name (default: gpt-5-mini)"
    )
    parser.add_argument(
        "--task",
        default=None,
        help="Run one task and exit. If omitted, starts interactive mode.",
    )
    parser.add_argument(
        "--thread-id",
        default="demo-thread",
        help="Thread ID for memory in this run.",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Start a local web chatbot server.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host for --serve mode (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for --serve mode (default: 8000).",
    )
    args = parser.parse_args()

    graph = build_agent(args.model)
    try:
        if args.serve:
            serve_web_chat(
                graph,
                host=args.host,
                port=args.port,
                thread_id=args.thread_id,
            )
            return
        if args.task:
            print(run_once(graph, args.task, thread_id=args.thread_id))
            return
        interactive_chat(graph, thread_id=args.thread_id)
    finally:
        # Ensure Playwright driver is closed on the same worker thread.
        BROWSER.close()


if __name__ == "__main__":
    main()
