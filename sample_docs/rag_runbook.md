# Knowledge Base QA Runbook

The QA workflow follows four steps: rewrite the user query, retrieve relevant document chunks, generate an answer with citations, and verify that every factual claim has supporting evidence.

A retrieval confidence score below 0.18 should trigger a fallback answer. The fallback answer should explain that the knowledge base does not contain enough evidence.

Documents can be added incrementally. New documents should be chunked, indexed, and evaluated against a small question set before release.
