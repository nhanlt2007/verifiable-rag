"""Lightweight Hugging Face Space Demo App for Verifiable RAG (Phase E4).

Supports:
1. Precomputed showcase mode (``demo/examples.json``, explicitly labeled "kết quả tính sẵn", 0 LLM).
2. Live mode (``POST /api/query``):
   - Runs deterministic Fact Store routing (``src.factstore.router.FactStoreRouter``) when
     ``data/facts.db`` is available (0 LLM, ~6–20 ms).
   - For queries requiring the RAG + LLM path:
     - If no API key (``GEMINI_API_KEY`` / ``GOOGLE_API_KEY`` / ``OPENAI_API_KEY``) is set,
       returns HTTP 200 with explicit ``"LLM chưa bật"`` status (never HTTP 500, never fabricates).
     - If an API key and Qdrant index are available, delegates to ``RAGAnswerGenerator``.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent
if not (REPO_ROOT / "demo" / "examples.json").exists():
    REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_EXAMPLES_PATH = REPO_ROOT / "demo" / "examples.json"
DEFAULT_FACTS_DB_PATH = Path(os.getenv("RAG_FACTS_DB_PATH", str(REPO_ROOT / "data" / "facts.db")))
DEFAULT_QDRANT_PATH = Path(os.getenv("RAG_DB_PATH", str(REPO_ROOT / "data" / "qdrant_db")))

LLM_DISABLED_STATUS = "LLM chưa bật"
LLM_DISABLED_MESSAGE = (
    "LLM chưa bật — câu hỏi này cần đường RAG gọi mô hình ngôn ngữ (LLM), "
    "nhưng môi trường hiện chưa cấu hình GEMINI_API_KEY hoặc OPENAI_API_KEY. "
    "Hãy xem các ví dụ có nhãn 'kết quả tính sẵn', thử câu tra cứu thuộc Kho dữ kiện xác định, "
    "hoặc cấu hình API key trong Secrets để bật đầy đủ đường RAG."
)

app = FastAPI(
    title="Verifiable RAG — HF Space Demo",
    version="4.0.0",
    description="Demo kết quả tính sẵn (Fact Store, 0 LLM) + chế độ chạy thật (hiển thị 'LLM chưa bật' khi thiếu khóa API).",
)


class DemoQueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


class DemoQueryResponse(BaseModel):
    mode: str
    label: str
    answer: str
    has_sufficient_context: bool
    answer_mode: str
    guardrail_reason: str | None = None
    llm_enabled: bool
    llm_status: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    fact_provenance: dict[str, Any] | None = None
    latency_ms: float


DemoQueryRequest.model_rebuild()
DemoQueryResponse.model_rebuild()


def _has_llm_api_key() -> bool:
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        if (os.getenv(var) or "").strip():
            return True
    return False


def _load_examples(examples_path: Path | None = None) -> dict[str, Any]:
    path = examples_path or DEFAULT_EXAMPLES_PATH
    if not path.exists():
        return {"schema_version": 1, "label": "kết quả tính sẵn", "examples": []}
    return json.loads(path.read_text(encoding="utf-8"))


def _build_router(facts_db_path: Path | None = None) -> Any | None:
    db_path = facts_db_path or DEFAULT_FACTS_DB_PATH
    if not db_path.exists():
        return None
    from src.factstore.router import FactStoreRouter

    return FactStoreRouter(db_path=db_path)


def _match_precomputed(question: str, examples_payload: dict[str, Any]) -> dict[str, Any] | None:
    norm_q = " ".join(question.strip().lower().split())
    for ex in examples_payload.get("examples", []):
        if " ".join(str(ex.get("question", "")).strip().lower().split()) == norm_q:
            return ex
    return None


@app.get("/health")
async def health() -> dict[str, Any]:
    examples = _load_examples()
    llm_on = _has_llm_api_key()
    return {
        "status": "ok",
        "precomputed_examples": len(examples.get("examples", [])),
        "fact_store_available": DEFAULT_FACTS_DB_PATH.exists(),
        "qdrant_available": DEFAULT_QDRANT_PATH.exists(),
        "llm_enabled": llm_on,
        "llm_status": "LLM đã bật" if llm_on else LLM_DISABLED_STATUS,
    }


@app.get("/api/examples")
async def get_examples() -> dict[str, Any]:
    return _load_examples()


@app.post("/api/query", response_model=DemoQueryResponse)
async def run_demo_query(req: DemoQueryRequest) -> DemoQueryResponse:
    started = time.perf_counter()
    llm_on = _has_llm_api_key()
    question = req.question.strip()

    # 1. Try live deterministic Fact Store (0 LLM) whenever facts.db is available
    router = _build_router()
    if router is not None:
        route_res = router.route(question)
        if route_res.action in {"answer", "refuse"}:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return DemoQueryResponse(
                mode="live_fact_store",
                label="chạy thật (Fact Store — 0 LLM)",
                answer=route_res.answer,
                has_sufficient_context=route_res.action == "answer",
                answer_mode="fact_store",
                guardrail_reason=route_res.guardrail_reason,
                llm_enabled=llm_on,
                llm_status="LLM đã bật" if llm_on else LLM_DISABLED_STATUS,
                citations=[
                    {
                        "source_file": f.source_file,
                        "page": f.page,
                        "chunk_id": f.chunk_id,
                        "line_code": f.line_code,
                        "statement": f.statement,
                    }
                    for f in route_res.used_facts
                ],
                fact_provenance=route_res.fact_provenance,
                latency_ms=elapsed_ms,
            )

    # 2. If facts.db is not mounted on Space, still serve exact precomputed match clearly labeled
    examples_payload = _load_examples()
    pre = _match_precomputed(question, examples_payload)
    if pre is not None and router is None:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return DemoQueryResponse(
            mode="precomputed",
            label="kết quả tính sẵn",
            answer=str(pre["answer"]),
            has_sufficient_context=bool(pre["has_sufficient_context"]),
            answer_mode=str(pre.get("answer_mode", "fact_store")),
            guardrail_reason=pre.get("guardrail_reason"),
            llm_enabled=llm_on,
            llm_status="LLM đã bật" if llm_on else LLM_DISABLED_STATUS,
            citations=list(pre.get("citations", [])),
            fact_provenance=pre.get("fact_provenance"),
            latency_ms=elapsed_ms,
        )

    # 3. Query requires RAG + LLM path: if no API key configured, explicitly report "LLM chưa bật"
    if not llm_on:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return DemoQueryResponse(
            mode="live_llm_disabled",
            label="chạy thật (LLM chưa bật)",
            answer=LLM_DISABLED_MESSAGE,
            has_sufficient_context=False,
            answer_mode="rag",
            guardrail_reason="llm_disabled",
            llm_enabled=False,
            llm_status=LLM_DISABLED_STATUS,
            citations=[],
            fact_provenance=None,
            latency_ms=elapsed_ms,
        )

    # 4. API key exists: run full Verifiable RAG if Qdrant index is present
    if not DEFAULT_QDRANT_PATH.exists() and not (os.getenv("QDRANT_URL") or "").strip():
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return DemoQueryResponse(
            mode="live_no_qdrant",
            label="chạy thật (chưa có chỉ mục Qdrant)",
            answer=(
                "Chưa tìm thấy chỉ mục Qdrant cục bộ (`data/qdrant_db/`) hoặc `QDRANT_URL`. "
                "Vui lòng dựng chỉ mục theo hướng dẫn trong README trước khi chạy đường RAG."
            ),
            has_sufficient_context=False,
            answer_mode="rag",
            guardrail_reason="qdrant_unavailable",
            llm_enabled=True,
            llm_status="LLM đã bật",
            citations=[],
            fact_provenance=None,
            latency_ms=elapsed_ms,
        )

    from src.generation.answer_generator import GuardrailConfig, RAGAnswerGenerator

    gen = RAGAnswerGenerator(
        db_path=str(DEFAULT_QDRANT_PATH),
        guardrail_config=GuardrailConfig.from_env(),
        provider=os.getenv("LLM_PROVIDER", "auto"),
        require_llm=True,
    )
    ans = gen.generate(question)
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return DemoQueryResponse(
        mode="live_rag",
        label="chạy thật (Verifiable RAG)",
        answer=ans.answer,
        has_sufficient_context=ans.has_sufficient_context,
        answer_mode=ans.answer_mode,
        guardrail_reason=ans.guardrail_reason,
        llm_enabled=True,
        llm_status="LLM đã bật",
        citations=[
            {
                "source_file": c.source_file,
                "page": c.page,
                "chunk_id": c.chunk_id,
                "rerank_score": c.rerank_score,
            }
            for c in ans.citations
        ],
        fact_provenance=ans.fact_provenance,
        latency_ms=elapsed_ms,
    )


_HTML_PAGE = """<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Verifiable RAG — Demo (Fact Store + RAG)</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }
    .wrap { max-width: 960px; margin: 0 auto; padding: 24px 16px 48px; }
    h1 { margin: 0 0 8px; font-size: 1.6rem; }
    .sub { color: #94a3b8; margin: 0 0 20px; font-size: 0.95rem; }
    .badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; margin-right: 6px; }
    .b-pre { background: #1e3a8a; color: #bfdbfe; }
    .b-ok { background: #14532d; color: #bbf7d0; }
    .b-ref { background: #7f1d1d; color: #fecaca; }
    .b-warn { background: #78350f; color: #fde68a; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; margin-bottom: 16px; }
    textarea { width: 100%; box-sizing: border-box; background: #0f172a; color: #f8fafc; border: 1px solid #475569; border-radius: 8px; padding: 10px; font-size: 0.95rem; min-height: 70px; }
    button { background: #2563eb; color: white; border: none; border-radius: 8px; padding: 9px 16px; font-weight: 600; cursor: pointer; margin-top: 8px; }
    button:hover { background: #1d4ed8; }
    .ex-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 10px; }
    .ex-btn { text-align: left; background: #0f172a; border: 1px solid #334155; color: #e2e8f0; padding: 10px 12px; border-radius: 8px; font-size: 0.85rem; margin-top: 0; }
    .ex-btn:hover { border-color: #60a5fa; background: #172554; }
    pre { white-space: pre-wrap; background: #0f172a; padding: 12px; border-radius: 8px; font-size: 0.85rem; overflow-x: auto; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Verifiable RAG — Hỏi-Đáp BCTC Việt Nam Có Kiểm Chứng</h1>
    <p class="sub">Kết hợp Kho dữ kiện xác định (0 LLM) &amp; Verifiable RAG. <span id="status-pill" class="badge b-warn">Đang tải trạng thái...</span></p>

    <div class="card">
      <h2 style="margin-top:0;font-size:1.05rem;">Chế độ chạy thật (Live)</h2>
      <textarea id="q" placeholder="Nhập câu hỏi BCTC (ví dụ: Tổng cộng tài sản của Domenal (DMN) tại ngày 31/12/2024 là bao nhiêu?)"></textarea>
      <button id="ask-btn">Gửi câu hỏi</button>
      <div id="live-out" style="margin-top:12px;"></div>
    </div>

    <div class="card">
      <h2 style="margin-top:0;font-size:1.05rem;">Ví dụ mẫu — <span class="badge b-pre">kết quả tính sẵn</span> (Fact Store &amp; Từ chối, 0 LLM)</h2>
      <div id="ex-list" class="ex-grid"></div>
      <div id="ex-out" style="margin-top:12px;"></div>
    </div>
  </div>
  <script>
    function esc(s){ return String(s||'').replace(/[&<>]/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c])); }
    function renderResult(target, d){
      const statusBadge = d.guardrail_reason === 'llm_disabled'
        ? '<span class="badge b-warn">LLM chưa bật</span>'
        : (d.has_sufficient_context ? '<span class="badge b-ok">Đã kiểm chứng</span>' : '<span class="badge b-ref">Từ chối an toàn</span>');
      const cites = (d.citations||[]).map(c=>`<li><code>${esc(c.source_file)} | p.${esc(c.page)} | ${esc(c.chunk_id)}</code></li>`).join('');
      target.innerHTML = `
        <div><span class="badge b-pre">${esc(d.label)}</span>${statusBadge}<span class="badge" style="background:#334155;">${esc(d.answer_mode)} • ${esc(d.latency_ms ?? d.precomputed_latency_ms ?? 0)} ms</span></div>
        <pre>${esc(d.answer)}</pre>
        ${cites ? '<ul style="margin:6px 0 0 18px;font-size:0.84rem;">'+cites+'</ul>' : ''}
      `;
    }
    fetch('/health').then(r=>r.json()).then(h=>{
      const p = document.getElementById('status-pill');
      p.textContent = `${h.llm_status} • Fact Store: ${h.fact_store_available ? 'sẵn sàng' : 'chế độ tính sẵn'} • ${h.precomputed_examples} ví dụ`;
      p.className = 'badge ' + (h.llm_enabled ? 'b-ok' : 'b-warn');
    });
    fetch('/api/examples').then(r=>r.json()).then(data=>{
      const list = document.getElementById('ex-list');
      const out = document.getElementById('ex-out');
      (data.examples||[]).forEach(ex=>{
        const b = document.createElement('button');
        b.className = 'ex-btn';
        b.innerHTML = `<strong>${esc(ex.example_id)}</strong> (${esc(ex.category)})<br/>${esc(ex.question)}`;
        b.onclick = ()=>{ renderResult(out, ex); };
        list.appendChild(b);
      });
    });
    document.getElementById('ask-btn').onclick = async ()=>{
      const q = document.getElementById('q').value.trim();
      if(!q) return;
      const out = document.getElementById('live-out');
      out.textContent = 'Đang xử lý...';
      const r = await fetch('/api/query', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({question:q})});
      const d = await r.json();
      renderResult(out, d);
    };
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse(content=_HTML_PAGE)
