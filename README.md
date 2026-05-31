# 企业知识库 RAG 问答平台

这是一个面向企业内部文档问答的完整 RAG 应用，而不是单脚本 demo。项目包含知识库管理、问答工作台、引用校验、Trace 可观测、评测中心、问答历史和 Markdown 导出。

项目默认离线可运行，不依赖真实 LLM API。后续可以把检索器替换成 FAISS/Chroma，把回答生成替换成 OpenAI 兼容模型。

## 项目亮点

- 完整产品闭环：文档导入、切分、检索、回答、引用、评测、历史记录、导出报告都能在本地跑通。
- 可观测 RAG：每次问答返回 query rewrite、retrieve、fallback、verify 等 Trace，方便定位召回差、低置信度、引用缺失等问题。
- 企业场景兜底：当检索证据不足时不强答，返回人工复核提示，降低制度问答里的幻觉风险。
- 工程化边界清晰：`src/` 负责 RAG 核心链路，`app/` 负责数据库、服务、评测和导出，`web/` 负责操作台。
- 零依赖可演示：只使用 Python 标准库和浏览器即可运行，适合简历项目、面试演示和后续扩展。

## 功能

- 文档导入：支持在页面粘贴制度、FAQ、项目资料，自动切分并写入 SQLite。
- RAG 问答：查询改写、检索召回、置信度判断、带引用回答生成。
- 低置信度兜底：证据不足时不强答，提示人工复核。
- Trace 可观测：展示 query rewrite、retrieve、verify 等节点的中间结果。
- 评测中心：运行 `eval/questions.jsonl`，输出 citation accuracy、term accuracy、fallback count。
- 导出报告：将单次问答导出为 Markdown 报告。

## 项目结构

```text
app/
  database.py           SQLite schema and helper
  knowledge_service.py  document ingest, chunk storage, ask service
  eval_service.py       evaluation runner
  export_service.py     Markdown export
  server.py             standard-library HTTP API and static server
src/
  rag_agent.py          core RAG pipeline
web/
  index.html            application UI
  styles.css
  app.js
sample_docs/            seed knowledge base
eval/questions.jsonl    evaluation set
tests/                  smoke tests
```

## 架构

```text
Web Console
  |
  | HTTP API
  v
app/server.py
  |
  +--> KnowledgeService --> SQLite documents / chunks / qa_sessions
  |        |
  |        v
  |      RAGPipeline --> query rewrite --> retrieval --> confidence gate --> answer --> verify
  |
  +--> EvalService -----> eval/questions.jsonl -> metrics
  |
  +--> ExportService ---> exports/qa_session_*.md
```

## 运行

项目不需要安装额外依赖，Python 3.11+ 即可。

```bash
python -m app.server
```

打开：

```text
http://127.0.0.1:8013
```

命令行 demo 仍然可用：

```bash
python -m src.rag_agent "Which approval is needed for a 2500 CNY refund?"
```

测试：

```bash
python -m pytest tests
```

测试覆盖：

- 核心 RAG：命中引用、未知问题低置信度兜底。
- 文档服务：样例文档增量 seed、文档 chunk 入库。
- 评测服务：复用真实问答链路并持久化评测记录。
- 导出服务：将问答会话写成 Markdown 报告。

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/documents` | list documents and chunk count |
| `POST` | `/api/documents` | ingest `{title, content}` |
| `POST` | `/api/ask` | ask `{query}` |
| `GET` | `/api/sessions` | list QA history |
| `POST` | `/api/eval` | run evaluation set |
| `GET` | `/api/export/{session_id}` | export one QA session as Markdown |

## 设计说明

核心链路在 `src/rag_agent.py`：

```text
query -> query rewrite -> retrieval -> confidence gate -> answer generation -> citation verification -> trace
```

应用层在 `app/`：

- `KnowledgeService` 将文档、chunk、问答历史写入 SQLite。
- `EvalService` 复用同一条问答链路做离线评测。
- `ExportService` 生成可提交或归档的 Markdown 问答报告。
- `server.py` 提供 API 和静态页面服务。

## 面试讲解建议

可以按 4 分钟讲：

1. 业务目标：企业内部制度、FAQ、运维文档经常分散，普通关键词搜索无法直接给出带证据的答案。
2. 核心链路：文档切分入库后，问题先做查询改写，再检索 chunk，用置信度门控决定是否回答，最后做引用校验并输出 Trace。
3. 工程实现：用 SQLite 管理文档、chunk、会话和评测记录，前端操作台能导入文档、提问、跑评测和导出报告。
4. 风险控制：低置信度兜底、引用列表、Trace 观测和离线评测，都是为了减少企业知识库问答里的幻觉和不可解释问题。

## 后续升级

- 检索：`LexicalRetriever` -> FAISS / Chroma / pgvector。
- 生成：`generate_answer()` -> OpenAI-compatible LLM。
- 服务：标准库 HTTP server -> FastAPI。
- 观测：`TraceEvent` -> OpenTelemetry / LangSmith。
- 权限：documents/chunks 增加部门、角色、密级字段。
