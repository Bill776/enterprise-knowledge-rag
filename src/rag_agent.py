from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")
ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "sample_docs"

# 英文停用词会让无关问题误命中文档，比如 "what/is/the"。
# 在真实项目里，这里通常会替换成分词器、停用词表或 embedding 模型的预处理。
STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "for",
    "how",
    "is",
    "of",
    "the",
    "to",
    "what",
    "when",
    "which",
    "with",
}


@dataclass(frozen=True)
class DocumentChunk:
    # 文档切分后的最小检索单元。真实 RAG 系统一般会额外保存页码、标题层级、权限等元数据。
    doc_id: str
    chunk_id: str
    text: str
    tokens: tuple[str, ...]


@dataclass(frozen=True)
class RetrievalHit:
    # 一条检索结果：命中的 chunk + 检索分数。分数会用于排序和低置信度兜底判断。
    chunk: DocumentChunk
    score: float


@dataclass
class TraceEvent:
    # 记录每个节点的中间状态，方便排查回答错误到底发生在改写、检索、生成还是校验阶段。
    node: str
    message: str
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass
class RAGResponse:
    # 对外返回的完整结果。面试时重点讲：answer 给用户看，citations/trace 给系统调试和评测用。
    query: str
    rewritten_query: str
    answer: str
    citations: list[str]
    confidence: float
    trace: list[TraceEvent]


def tokenize(text: str) -> tuple[str, ...]:
    # 这里用轻量正则切词，支持英文单词、数字和中文单字；真实项目可换成 jieba、tiktoken 或 embedding 前处理。
    return tuple(token.lower() for token in TOKEN_RE.findall(text) if token.lower() not in STOP_WORDS)


def split_sentences(text: str) -> list[str]:
    pieces = re.split(r"(?<=[.!?。！？])\s+", text.strip())
    return [piece.strip() for piece in pieces if piece.strip()]


class KnowledgeBase:
    # 负责把 sample_docs 中的企业文档加载成 chunk 列表，相当于简化版的“文档解析 + 切分 + 入库”。
    def __init__(self, docs_dir: Path = DOCS_DIR) -> None:
        self.docs_dir = docs_dir
        self.chunks = self._load_chunks()

    def _load_chunks(self) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        for path in sorted(self.docs_dir.glob("*.md")):
            # Demo 中按空行切分段落；生产环境通常会按标题、页码、token 数和语义边界做更精细的 chunking。
            paragraphs = [p.strip() for p in path.read_text(encoding="utf-8").split("\n\n") if p.strip()]
            for index, paragraph in enumerate(paragraphs, start=1):
                clean = paragraph.replace("#", "").strip()
                chunks.append(
                    DocumentChunk(
                        doc_id=path.stem,
                        chunk_id=f"{path.stem}:{index}",
                        text=clean,
                        tokens=tokenize(clean),
                    )
                )
        return chunks


class QueryRewriter:
    # 查询改写节点：把用户原始问题扩展成更容易召回文档的检索查询。
    # 这里用同义词表模拟，真实项目可以换成 LLM rewrite 或 multi-query retrieval。
    SYNONYMS = {
        "approval": ["review", "confirmation", "human"],
        "approve": ["review", "confirmation", "human"],
        "refund": ["money", "finance"],
        "confidence": ["uncertain", "fallback", "evidence"],
        "log": ["audit", "trace", "record"],
    }

    def rewrite(self, query: str) -> str:
        tokens = tokenize(query)
        expansions: list[str] = []
        for token in tokens:
            expansions.extend(self.SYNONYMS.get(token, []))
        # dict.fromkeys 用来去重并保持顺序，避免扩展词重复影响检索分数。
        expanded = " ".join(dict.fromkeys([query, *expansions]))
        return expanded.strip()


class LexicalRetriever:
    # 轻量检索器：用 TF-IDF 风格的词重合分数模拟向量检索和 rerank 的效果。
    # 面试时可以说这里是可替换边界，后续能换成 FAISS/Chroma/pgvector。
    def __init__(self, chunks: Iterable[DocumentChunk]) -> None:
        self.chunks = list(chunks)
        self.idf = self._compute_idf(self.chunks)

    @staticmethod
    def _compute_idf(chunks: list[DocumentChunk]) -> dict[str, float]:
        doc_count = max(len(chunks), 1)
        df: dict[str, int] = {}
        for chunk in chunks:
            for token in set(chunk.tokens):
                df[token] = df.get(token, 0) + 1
        # IDF 让“finance/approval”这类稀有关键词比“system/document”这类常见词更有区分度。
        return {token: math.log((doc_count + 1) / (count + 1)) + 1 for token, count in df.items()}

    def search(self, query: str, limit: int = 4) -> list[RetrievalHit]:
        query_tokens = tokenize(query)
        query_set = set(query_tokens)
        hits: list[RetrievalHit] = []
        for chunk in self.chunks:
            if not chunk.tokens:
                continue
            overlap = query_set.intersection(chunk.tokens)
            weighted_overlap = sum(self.idf.get(token, 1.0) for token in overlap)
            length_penalty = math.sqrt(len(set(chunk.tokens)))
            # 长 chunk 更容易碰巧包含关键词，因此用长度惩罚避免“长文本天然高分”。
            score = weighted_overlap / length_penalty if length_penalty else 0.0
            if score > 0:
                hits.append(RetrievalHit(chunk=chunk, score=round(score, 4)))
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:limit]


class AnswerVerifier:
    # 引用校验节点：检查回答是否有检索证据支撑。
    # 当前是启发式实现；真实系统可做 citation grounding、claim-level verification 或 LLM judge。
    def verify(self, answer: str, hits: list[RetrievalHit]) -> tuple[bool, list[str]]:
        citations = [hit.chunk.chunk_id for hit in hits if hit.score > 0]
        has_support = bool(citations) and any(keyword in answer.lower() for keyword in ["according", "policy", "runbook", "knowledge"])
        return has_support, citations


class RAGPipeline:
    # 总控 Pipeline，把多个节点串成一条可观测 RAG 工作流。
    # 这层是之后接 LangGraph/FastAPI/队列任务时最应该保留的稳定边界。
    def __init__(self, docs_dir: Path = DOCS_DIR, chunks: Iterable[DocumentChunk] | None = None) -> None:
        kb_chunks = list(chunks) if chunks is not None else KnowledgeBase(docs_dir).chunks
        self.rewriter = QueryRewriter()
        self.retriever = LexicalRetriever(kb_chunks)
        self.verifier = AnswerVerifier()

    def answer(self, query: str) -> RAGResponse:
        trace: list[TraceEvent] = []

        # 1. Query Rewrite：提升召回率，尤其是用户用词和文档用词不一致时。
        rewritten = self.rewriter.rewrite(query)
        trace.append(TraceEvent("query_rewrite", "Expanded query terms", {"rewritten_query": rewritten}))

        # 2. Retrieve：检索候选 chunk，并把命中项和分数写入 trace，便于调参和复盘。
        hits = self.retriever.search(rewritten)
        trace.append(TraceEvent("retrieve", "Retrieved document chunks", {"hits": [(h.chunk.chunk_id, h.score) for h in hits]}))

        # 3. Confidence Gate：最高分太低时不强答，直接走兜底，降低企业场景里的幻觉风险。
        confidence = hits[0].score if hits else 0.0
        if confidence < 0.18:
            answer = "The knowledge base does not contain enough evidence to answer this confidently. Please route this question to a human reviewer."
            citations: list[str] = []
            trace.append(TraceEvent("fallback", "Low retrieval confidence", {"confidence": confidence}))
            return RAGResponse(query, rewritten, answer, citations, confidence, trace)

        # 4. Generate：当前用模板拼 evidence；真实项目这里替换为 LLM，并要求模型保留 citations。
        answer = self.generate_answer(query, hits)

        # 5. Verify：生成后再检查引用支撑，不通过就返回人工复核提示。
        supported, citations = self.verifier.verify(answer, hits)
        trace.append(TraceEvent("verify", "Checked citation support", {"supported": supported, "citations": citations}))
        if not supported:
            answer = "I found related documents, but the answer could not be verified against citations. Please request human review."
        return RAGResponse(query, rewritten, answer, citations, confidence, trace)

    @staticmethod
    def generate_answer(query: str, hits: list[RetrievalHit]) -> str:
        # 为了离线可跑，这里没有调用大模型，而是抽取 top chunks 的前几句作为 evidence。
        # 接 LLM 时可以把 hits 转成 context，并让模型按“答案 + 引用”格式输出。
        evidence = " ".join(sentence for hit in hits[:2] for sentence in split_sentences(hit.chunk.text)[:2])
        return f"According to the knowledge base, {evidence}"


def format_response(response: RAGResponse) -> str:
    # CLI 展示层：把用户答案、引用和 trace 都打印出来，方便演示“可观测 RAG”。
    trace = "\n".join(f"- {event.node}: {event.message} {event.metadata}" for event in response.trace)
    citations = ", ".join(response.citations) if response.citations else "none"
    return (
        f"Query: {response.query}\n"
        f"Rewritten: {response.rewritten_query}\n"
        f"Confidence: {response.confidence:.4f}\n"
        f"Citations: {citations}\n\n"
        f"Answer:\n{response.answer}\n\n"
        f"Trace:\n{trace}\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Enterprise knowledge RAG demo")
    parser.add_argument("query", nargs="?", default="How does approval work?")
    args = parser.parse_args()
    pipeline = RAGPipeline()
    print(format_response(pipeline.answer(args.query)))


if __name__ == "__main__":
    main()
