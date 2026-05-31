const $ = (id) => document.getElementById(id);

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "request failed");
  return data;
}

function formatDate(ts) {
  return new Date(ts * 1000).toLocaleString();
}

async function loadDocuments() {
  const data = await api("/api/documents");
  $("docList").innerHTML = data.documents.map((doc) => `
    <div class="doc-item">
      <strong>${doc.title}</strong>
      <span>${doc.chunk_count} chunks · ${formatDate(doc.created_at)}</span>
    </div>
  `).join("");
}

async function loadSessions() {
  const data = await api("/api/sessions");
  $("sessionList").innerHTML = data.sessions.map((session) => `
    <div class="session-item">
      <div>
        <strong>${session.query}</strong>
        <p>confidence=${Number(session.confidence).toFixed(4)} · citations=${session.citations.join(", ") || "none"}</p>
      </div>
      <button class="secondary" onclick="exportSession(${session.id})">导出</button>
    </div>
  `).join("");
}

function renderTrace(trace) {
  $("traceBox").innerHTML = trace.map((event) => `
    <div class="trace-item">
      <strong>${event.node}</strong> · ${event.message}
      <code>${JSON.stringify(event.metadata, null, 2)}</code>
    </div>
  `).join("");
}

function renderCitations(result) {
  const citations = result.citations.length ? result.citations : ["no citation"];
  $("citationBox").innerHTML = [
    `<span class="pill">confidence ${Number(result.confidence).toFixed(4)}</span>`,
    ...citations.map((citation) => `<span class="pill">${citation}</span>`),
  ].join("");
}

async function ask() {
  const query = $("queryInput").value.trim();
  if (!query) return;
  $("answerBox").textContent = "检索和生成中...";
  const result = await api("/api/ask", {
    method: "POST",
    body: JSON.stringify({ query }),
  });
  $("answerBox").textContent = result.answer;
  renderCitations(result);
  renderTrace(result.trace);
  await loadSessions();
}

async function addDocument() {
  const title = $("docTitle").value.trim() || "Manual Document";
  const content = $("docContent").value.trim();
  if (!content) {
    alert("请先粘贴文档内容");
    return;
  }
  await api("/api/documents", {
    method: "POST",
    body: JSON.stringify({ title, content }),
  });
  $("docTitle").value = "";
  $("docContent").value = "";
  await loadDocuments();
}

async function runEval() {
  $("evalStatus").textContent = "运行中...";
  const result = await api("/api/eval", {
    method: "POST",
    body: JSON.stringify({ name: "web_eval" }),
  });
  const metrics = result.metrics;
  $("evalStatus").textContent = `run #${result.run_id}`;
  $("evalBox").innerHTML = `
    <div class="metric-row">
      <div class="metric"><span>Total</span><strong>${metrics.total}</strong></div>
      <div class="metric"><span>Citation Acc</span><strong>${metrics.citation_accuracy}</strong></div>
      <div class="metric"><span>Term Acc</span><strong>${metrics.term_accuracy}</strong></div>
      <div class="metric"><span>Fallback</span><strong>${metrics.fallback_count}</strong></div>
    </div>
  `;
}

async function exportSession(sessionId) {
  const result = await api(`/api/export/${sessionId}`);
  const blob = new Blob([result.content], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `qa_session_${sessionId}.md`;
  link.click();
  URL.revokeObjectURL(url);
}

$("askBtn").addEventListener("click", ask);
$("addDocBtn").addEventListener("click", addDocument);
$("evalBtn").addEventListener("click", runEval);
$("refreshBtn").addEventListener("click", loadSessions);

loadDocuments();
loadSessions();
