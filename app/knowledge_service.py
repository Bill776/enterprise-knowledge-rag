from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from app.database import Database
from src.rag_agent import DocumentChunk, RAGPipeline, tokenize


class KnowledgeService:
    def __init__(self, db: Database | None = None) -> None:
        self.db = db or Database()

    def ingest_text(self, title: str, content: str, source: str = "manual") -> dict[str, Any]:
        # 文档先落库，再用数据库 id 生成 chunk_key，保证前端引用和历史会话可以追溯到原文。
        document_id = self.db.execute(
            "INSERT INTO documents(title, source, content, created_at) VALUES (?, ?, ?, ?)",
            (title.strip() or "Untitled Document", source, content, self.db.now()),
        )
        chunks = self.chunk_text(document_id, content)
        for chunk in chunks:
            self.db.execute(
                "INSERT INTO chunks(document_id, chunk_key, text, tokens_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (document_id, chunk.chunk_id, chunk.text, self.db.dumps(chunk.tokens), self.db.now()),
            )
        return {"document_id": document_id, "chunk_count": len(chunks)}

    def ingest_file(self, path: Path) -> dict[str, Any]:
        content = path.read_text(encoding="utf-8")
        return self.ingest_text(path.stem, content, source=str(path))

    def seed_sample_docs(self, docs_dir: Path) -> dict[str, Any]:
        existing_by_source = {
            row["source"]: row
            for row in self.db.query(
                "SELECT id, source, content FROM documents WHERE source LIKE ?",
                (f"{docs_dir}%",),
            )
        }
        total_chunks = 0
        total_docs = 0
        updated_docs = 0
        for path in sorted(docs_dir.glob("*.md")):
            source = str(path)
            content = path.read_text(encoding="utf-8")
            existing = existing_by_source.get(source)
            if existing and existing["content"] == content:
                continue
            if existing:
                result = self.refresh_document(int(existing["id"]), path.stem, content, source=source)
                updated_docs += 1
            else:
                result = self.ingest_text(path.stem, content, source=source)
                total_docs += 1
            total_chunks += int(result["chunk_count"])
        return {
            "seeded": total_docs > 0 or updated_docs > 0,
            "document_count": total_docs,
            "updated_count": updated_docs,
            "chunk_count": total_chunks,
        }

    def refresh_document(self, document_id: int, title: str, content: str, source: str) -> dict[str, Any]:
        # seed 文档内容发生变化时，先更新原文，再重建 chunks，避免旧索引继续影响演示和评测。
        self.db.execute(
            "UPDATE documents SET title = ?, source = ?, content = ?, created_at = ? WHERE id = ?",
            (title.strip() or "Untitled Document", source, content, self.db.now(), document_id),
        )
        self.db.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
        chunks = self.chunk_text(document_id, content)
        for chunk in chunks:
            self.db.execute(
                "INSERT INTO chunks(document_id, chunk_key, text, tokens_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (document_id, chunk.chunk_id, chunk.text, self.db.dumps(chunk.tokens), self.db.now()),
            )
        return {"document_id": document_id, "chunk_count": len(chunks)}

    @staticmethod
    def chunk_text(document_id: int, content: str) -> list[DocumentChunk]:
        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
        chunks: list[DocumentChunk] = []
        for index, paragraph in enumerate(paragraphs, start=1):
            clean = paragraph.replace("#", "").strip()
            chunks.append(
                DocumentChunk(
                    doc_id=str(document_id),
                    chunk_id=f"doc{document_id}:{index}",
                    text=clean,
                    tokens=tokenize(clean),
                )
            )
        return chunks

    def list_documents(self) -> list[dict[str, Any]]:
        rows = self.db.query(
            """
            SELECT d.id, d.title, d.source, d.created_at, COUNT(c.id) AS chunk_count
            FROM documents d
            LEFT JOIN chunks c ON c.document_id = d.id
            GROUP BY d.id
            ORDER BY d.created_at DESC
            """
        )
        return rows

    def load_chunks(self) -> list[DocumentChunk]:
        rows = self.db.query(
            """
            SELECT d.id AS doc_id, c.chunk_key, c.text, c.tokens_json
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            ORDER BY c.id ASC
            """
        )
        return [
            DocumentChunk(
                doc_id=str(row["doc_id"]),
                chunk_id=row["chunk_key"],
                text=row["text"],
                tokens=tuple(self.db.loads(row["tokens_json"])),
            )
            for row in rows
        ]

    def ask(self, query: str) -> dict[str, Any]:
        chunks = self.load_chunks()
        # 每次问答从 SQLite 重新加载最新 chunk，保证用户刚导入的文档可以立即被检索。
        pipeline = RAGPipeline(chunks=chunks)
        response = pipeline.answer(query)
        trace_payload = [asdict(event) for event in response.trace]
        session_id = self.db.execute(
            """
            INSERT INTO qa_sessions(query, rewritten_query, answer, confidence, citations_json, trace_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                response.query,
                response.rewritten_query,
                response.answer,
                response.confidence,
                self.db.dumps(response.citations),
                self.db.dumps(trace_payload),
                self.db.now(),
            ),
        )
        return {
            "session_id": session_id,
            "query": response.query,
            "rewritten_query": response.rewritten_query,
            "answer": response.answer,
            "confidence": response.confidence,
            "citations": response.citations,
            "trace": trace_payload,
        }

    def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.db.query(
            "SELECT * FROM qa_sessions ORDER BY created_at DESC LIMIT ?",
            (limit,),
        )
        for row in rows:
            row["citations"] = self.db.loads(row.pop("citations_json"))
            row["trace"] = self.db.loads(row.pop("trace_json"))
        return rows

    def get_session(self, session_id: int) -> dict[str, Any] | None:
        rows = self.db.query("SELECT * FROM qa_sessions WHERE id = ?", (session_id,))
        if not rows:
            return None
        row = rows[0]
        row["citations"] = self.db.loads(row.pop("citations_json"))
        row["trace"] = self.db.loads(row.pop("trace_json"))
        return row
