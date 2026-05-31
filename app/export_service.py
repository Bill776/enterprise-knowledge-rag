from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.knowledge_service import KnowledgeService


ROOT = Path(__file__).resolve().parents[1]
EXPORT_DIR = ROOT / "exports"


class ExportService:
    def __init__(self, knowledge: KnowledgeService | None = None, export_dir: Path = EXPORT_DIR) -> None:
        self.knowledge = knowledge or KnowledgeService()
        self.export_dir = export_dir

    def export_session_markdown(self, session_id: int) -> dict[str, Any] | None:
        session = self.knowledge.get_session(session_id)
        if not session:
            return None
        self.export_dir.mkdir(exist_ok=True)
        trace_lines = "\n".join(
            f"- `{event['node']}`: {event['message']} - {json.dumps(event.get('metadata', {}), ensure_ascii=False)}"
            for event in session["trace"]
        )
        content = f"""# RAG QA Report

## Query

{session['query']}

## Rewritten Query

{session['rewritten_query']}

## Answer

{session['answer']}

## Citations

{', '.join(session['citations']) if session['citations'] else 'None'}

## Confidence

{session['confidence']}

## Trace

{trace_lines}
"""
        path = self.export_dir / f"qa_session_{session_id}.md"
        path.write_text(content, encoding="utf-8")
        return {"path": str(path), "content": content}
