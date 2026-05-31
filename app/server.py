from __future__ import annotations

import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from app.eval_service import EvalService
from app.export_service import ExportService
from app.knowledge_service import KnowledgeService


ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"
SAMPLE_DOCS = ROOT / "sample_docs"


class AppContext:
    def __init__(self) -> None:
        self.knowledge = KnowledgeService()
        self.eval = EvalService(self.knowledge)
        self.export = ExportService(self.knowledge)
        self.knowledge.seed_sample_docs(SAMPLE_DOCS)


CTX = AppContext()


class RAGRequestHandler(BaseHTTPRequestHandler):
    server_version = "EnterpriseRAG/0.1"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/documents":
            return self.send_json({"documents": CTX.knowledge.list_documents()})
        if parsed.path == "/api/sessions":
            return self.send_json({"sessions": CTX.knowledge.list_sessions()})
        if parsed.path == "/api/evals":
            return self.send_json({"runs": CTX.eval.list_runs()})
        if parsed.path.startswith("/api/export/"):
            session_id = int(parsed.path.rsplit("/", 1)[-1])
            result = CTX.export.export_session_markdown(session_id)
            if not result:
                return self.send_json({"error": "session not found"}, status=404)
            return self.send_json(result)
        return self.serve_static(parsed.path)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        payload = self.read_json()
        if parsed.path == "/api/documents":
            title = str(payload.get("title") or "Manual Document")
            content = str(payload.get("content") or "")
            if not content.strip():
                return self.send_json({"error": "content is required"}, status=400)
            return self.send_json(CTX.knowledge.ingest_text(title, content, source="web"))
        if parsed.path == "/api/ask":
            query = str(payload.get("query") or "")
            if not query.strip():
                return self.send_json({"error": "query is required"}, status=400)
            return self.send_json(CTX.knowledge.ask(query))
        if parsed.path == "/api/eval":
            name = str(payload.get("name") or "web_eval")
            return self.send_json(CTX.eval.run_eval(name=name))
        return self.send_json({"error": "not found"}, status=404)

    def read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        body = self.rfile.read(length).decode("utf-8")
        return json.loads(body or "{}")

    def send_json(self, payload: dict, status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def serve_static(self, request_path: str) -> None:
        relative = "index.html" if request_path in {"", "/"} else request_path.lstrip("/")
        path = (WEB_DIR / relative).resolve()
        if not str(path).startswith(str(WEB_DIR.resolve())) or not path.exists() or not path.is_file():
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b"Not found")
            return
        content = path.read_bytes()
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.suffix == ".js":
            content_type = "text/javascript; charset=utf-8"
        if path.suffix == ".css":
            content_type = "text/css; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


def run(host: str = "127.0.0.1", port: int = 8013) -> None:
    server = ThreadingHTTPServer((host, port), RAGRequestHandler)
    print(f"Enterprise Knowledge RAG app running at http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    run()
