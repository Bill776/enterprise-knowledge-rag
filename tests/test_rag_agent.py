from src.rag_agent import RAGPipeline


def test_approval_query_returns_citation() -> None:
    response = RAGPipeline().answer("Which approval is needed for a 2500 CNY refund?")
    assert response.citations
    assert "approval" in response.answer.lower() or "finance" in response.answer.lower()


def test_unknown_query_falls_back() -> None:
    response = RAGPipeline().answer("What is the cafeteria menu tomorrow?")
    assert response.confidence < 0.18
    assert "human reviewer" in response.answer
