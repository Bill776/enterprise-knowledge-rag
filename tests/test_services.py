import json

from app.database import Database
from app.eval_service import EvalService
from app.export_service import ExportService
from app.knowledge_service import KnowledgeService


def make_service(tmp_path):
    db = Database(tmp_path / "knowledge.sqlite3")
    return KnowledgeService(db), db


def test_seed_sample_docs_adds_only_missing_documents(tmp_path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "approval_policy.md").write_text(
        "# Approval Policy\n\nRefunds above 2,000 CNY require manager approval and finance confirmation.",
        encoding="utf-8",
    )

    service, _ = make_service(tmp_path)
    first_seed = service.seed_sample_docs(docs_dir)

    assert first_seed["seeded"] is True
    assert first_seed["document_count"] == 1

    (docs_dir / "support_sla.md").write_text(
        "# Support SLA\n\nCritical incidents require a 15 minute first response.",
        encoding="utf-8",
    )
    second_seed = service.seed_sample_docs(docs_dir)

    assert second_seed["seeded"] is True
    assert second_seed["document_count"] == 1
    assert len(service.list_documents()) == 2

    third_seed = service.seed_sample_docs(docs_dir)

    assert third_seed["seeded"] is False
    assert third_seed["document_count"] == 0
    assert len(service.list_documents()) == 2


def test_seed_sample_docs_refreshes_changed_seed_document_chunks(tmp_path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    policy_path = docs_dir / "approval_policy.md"
    policy_path.write_text(
        "# Approval Policy\n\nRefunds above 2,000 CNY require manager approval.",
        encoding="utf-8",
    )

    service, _ = make_service(tmp_path)
    service.seed_sample_docs(docs_dir)

    policy_path.write_text(
        "# Approval Policy\n\nRefunds above 2,000 CNY require manager approval and finance confirmation.",
        encoding="utf-8",
    )
    second_seed = service.seed_sample_docs(docs_dir)

    assert second_seed["updated_count"] == 1
    assert len(service.list_documents()) == 1
    answer = service.ask("Which approval is needed for a 2500 CNY refund?")
    assert "finance confirmation" in answer["answer"]


def test_eval_service_persists_runs_to_injected_database(tmp_path) -> None:
    service, db = make_service(tmp_path)
    service.ingest_text(
        "Approval Policy",
        "Refunds above 2,000 CNY require both manager approval and finance confirmation.",
        source="unit-test",
    )
    eval_file = tmp_path / "questions.jsonl"
    eval_file.write_text(
        json.dumps(
            {
                "query": "Which approval is needed for a 2500 CNY refund?",
                "expected_terms": ["manager approval", "finance confirmation"],
            }
        ),
        encoding="utf-8",
    )

    result = EvalService(service).run_eval(path=eval_file, name="unit_eval")

    assert result["metrics"]["total"] == 1
    assert result["metrics"]["term_accuracy"] == 1.0
    rows = db.query("SELECT name FROM eval_runs")
    assert rows == [{"name": "unit_eval"}]


def test_export_service_writes_markdown_to_configured_directory(tmp_path) -> None:
    service, _ = make_service(tmp_path)
    service.ingest_text(
        "Approval Policy",
        "Refunds above 2,000 CNY require both manager approval and finance confirmation.",
        source="unit-test",
    )
    answer = service.ask("Which approval is needed for a 2500 CNY refund?")

    export_dir = tmp_path / "exports"
    exported = ExportService(service, export_dir=export_dir).export_session_markdown(answer["session_id"])

    assert exported is not None
    assert exported["path"].startswith(str(export_dir))
    assert "Which approval is needed" in exported["content"]
    assert "manager approval" in exported["content"]
    assert "'supported': True" not in exported["content"]
    assert '"supported": true' in exported["content"]
