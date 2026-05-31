from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.database import Database
from app.knowledge_service import KnowledgeService


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVAL_FILE = ROOT / "eval" / "questions.jsonl"


class EvalService:
    def __init__(self, knowledge: KnowledgeService | None = None, db: Database | None = None) -> None:
        self.knowledge = knowledge or KnowledgeService(db or Database())
        self.db = db or self.knowledge.db

    def run_eval(self, path: Path = DEFAULT_EVAL_FILE, name: str = "default_eval") -> dict[str, Any]:
        # 评测复用线上问答链路，而不是另写一套逻辑，避免“测试链路”和“产品链路”结果不一致。
        questions = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        details: list[dict[str, Any]] = []
        citation_hits = 0
        term_hits = 0
        fallback_count = 0
        for item in questions:
            result = self.knowledge.ask(item["query"])
            expected_citation = item.get("expected_citation")
            citation_hit = expected_citation in result["citations"] if expected_citation else bool(result["citations"])
            expected_terms = item.get("expected_terms", [])
            term_hit = all(term.lower() in result["answer"].lower() for term in expected_terms)
            fallback = not result["citations"]
            citation_hits += int(citation_hit)
            term_hits += int(term_hit)
            fallback_count += int(fallback)
            details.append(
                {
                    "query": item["query"],
                    "answer": result["answer"],
                    "citations": result["citations"],
                    "confidence": result["confidence"],
                    "citation_hit": citation_hit,
                    "term_hit": term_hit,
                    "fallback": fallback,
                }
            )
        total = max(len(questions), 1)
        metrics = {
            "total": len(questions),
            "citation_accuracy": round(citation_hits / total, 3),
            "term_accuracy": round(term_hits / total, 3),
            "fallback_count": fallback_count,
        }
        run_id = self.db.execute(
            "INSERT INTO eval_runs(name, metrics_json, details_json, created_at) VALUES (?, ?, ?, ?)",
            (name, self.db.dumps(metrics), self.db.dumps(details), self.db.now()),
        )
        return {"run_id": run_id, "metrics": metrics, "details": details}

    def list_runs(self) -> list[dict[str, Any]]:
        rows = self.db.query("SELECT * FROM eval_runs ORDER BY created_at DESC LIMIT 20")
        for row in rows:
            row["metrics"] = self.db.loads(row.pop("metrics_json"))
            row["details"] = self.db.loads(row.pop("details_json"))
        return rows
