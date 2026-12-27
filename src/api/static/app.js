(function () {
  "use strict";

  const htmlEl = document.documentElement;
  const themeToggle = document.getElementById("themeToggle");
  const themeIcon = document.getElementById("themeIcon");
  const themeLabel = document.getElementById("themeLabel");

  const healthPill = document.getElementById("healthPill");
  const healthText = document.getElementById("healthText");

  const queryForm = document.getElementById("queryForm");
  const questionInput = document.getElementById("questionInput");
  const thresholdRange = document.getElementById("thresholdRange");
  const thresholdValue = document.getElementById("thresholdValue");
  const submitBtn = document.getElementById("submitBtn");
  const submitBtnText = document.getElementById("submitBtnText");

  const errorBanner = document.getElementById("errorBanner");
  const apiKeyBar = document.getElementById("apiKeyBar");
  const apiKeyInput = document.getElementById("apiKeyInput");
  const saveApiKeyBtn = document.getElementById("saveApiKeyBtn");
  const emptyState = document.getElementById("emptyState");
  const loadingSkeleton = document.getElementById("loadingSkeleton");
  const resultSection = document.getElementById("resultSection");

  const statusBadge = document.getElementById("statusBadge");
  const reasonChip = document.getElementById("reasonChip");
  const questionEcho = document.getElementById("questionEcho");
  const answerBox = document.getElementById("answerBox");
  const citationCount = document.getElementById("citationCount");
  const citationList = document.getElementById("citationList");

  const telLatency = document.getElementById("telLatency");
  const telTokens = document.getElementById("telTokens");
  const telCost = document.getElementById("telCost");
  const telTokenBreakdown = document.getElementById("telTokenBreakdown");

  const verifyOkBadge = document.getElementById("verifyOkBadge");
  const verifiedNumbersBody = document.getElementById("verifiedNumbersBody");

  // Theme management
  function applyTheme(theme) {
    htmlEl.setAttribute("data-theme", theme);
    const isDark = theme === "dark";
    themeIcon.textContent = isDark ? "☀️" : "🌙";
    themeLabel.textContent = isDark ? "Sáng" : "Tối";
    try {
      localStorage.setItem("vrag_theme", theme);
    } catch (_) {}
  }

  const savedTheme = (() => {
    try {
      return localStorage.getItem("vrag_theme");
    } catch (_) {
      return null;
    }
  })();
  if (savedTheme === "dark" || savedTheme === "light") {
    applyTheme(savedTheme);
  }

  themeToggle.addEventListener("click", () => {
    const next = htmlEl.getAttribute("data-theme") === "dark" ? "light" : "dark";
    applyTheme(next);
  });

  // Threshold slider sync
  thresholdRange.addEventListener("input", () => {
    thresholdValue.textContent = Number(thresholdRange.value).toFixed(2);
  });

  // HTML escaping (XSS defense)
  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  // Format answer text highlighting [source_file | chunk_id] citations as clean pills
  function renderFormattedAnswer(text) {
    const escaped = escapeHtml(text || "");
    return escaped.replace(
      /\[([^\[\]]+\|[^\[\]]+)\]/g,
      '<span class="inline-cite">[$1]</span>'
    );
  }

  // Render source chunk Markdown (converting pipe tables into readable HTML tables)
  function renderSourceContent(rawText) {
    if (!rawText || !rawText.trim()) {
      return '<p class="muted-note">Không có nội dung đoạn nguồn đi kèm.</p>';
    }
    const lines = rawText.split(/\r?\n/);
    const blocks = [];
    let i = 0;

    const isTableLine = (l) => {
      const s = l.trim();
      return s.startsWith("|") && (s.match(/\|/g) || []).length >= 2;
    };
    const isSepLine = (l) => /^\|\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?$/.test(l.trim());
    const splitCells = (l) =>
      l
        .trim()
        .replace(/^\|/, "")
        .replace(/\|$/, "")
        .split("|")
        .map((c) => c.trim());

    while (i < lines.length) {
      if (isTableLine(lines[i])) {
        const tableLines = [];
        while (i < lines.length && isTableLine(lines[i])) {
          tableLines.push(lines[i]);
          i++;
        }
        if (tableLines.length >= 2 && isSepLine(tableLines[1])) {
          const headers = splitCells(tableLines[0]);
          const bodyRows = tableLines.slice(2).filter((r) => !isSepLine(r));
          let html = '<table class="source-md-table"><thead><tr>';
          headers.forEach((h) => {
            html += "<th>" + escapeHtml(h) + "</th>";
          });
          html += "</tr></thead><tbody>";
          bodyRows.forEach((row) => {
            const cells = splitCells(row);
            html += "<tr>";
            for (let c = 0; c < Math.max(headers.length, cells.length); c++) {
              html += "<td>" + escapeHtml(cells[c] || "") + "</td>";
            }
            html += "</tr>";
          });
          html += "</tbody></table>";
          blocks.push(html);
        } else {
          blocks.push('<pre class="source-pre">' + escapeHtml(tableLines.join("\n")) + "</pre>");
        }
      } else {
        const textLine = lines[i].trim();
        if (textLine) {
          const cleanedHeading = textLine.replace(/^#{1,6}\s+/, "");
          if (/^#{1,6}\s+/.test(textLine)) {
            blocks.push(
              '<p class="source-text-line source-heading">' +
                escapeHtml(cleanedHeading) +
                "</p>"
            );
          } else {
            blocks.push('<p class="source-text-line">' + escapeHtml(textLine) + "</p>");
          }
        }
        i++;
      }
    }
    return blocks.join("");
  }

  // Fetch GET /health on startup
  async function loadHealth() {
    try {
      const res = await fetch("/health", { headers: { Accept: "application/json" } });
      if (!res.ok) throw new Error("HTTP " + res.status);
      const data = await res.json();
      const isOk = data.status === "ok";
      healthPill.className = "health-pill " + (isOk ? "ok" : "degraded");
      const chunksStr = Number(data.total_chunks || 0).toLocaleString("vi-VN");
      const modelStr = data.llm_model || data.llm_provider || "llm";
      healthText.textContent = `${isOk ? "Sẵn sàng" : "Degraded"} · ${chunksStr} chunks · ${modelStr}`;
    } catch (_) {
      healthPill.className = "health-pill error";
      healthText.textContent = "Mất kết nối /health";
    }
  }

  // Parse derived entry formatted as "952.235.845.460 (= |4920733173313 - 3968497327853|)"
  function splitDerivedEntry(entry) {
    const m = String(entry).match(/^([^\(]+?)\s*\((.+)\)$/);
    if (m) {
      return { value: m[1].trim(), detail: m[2].trim() };
    }
    return { value: String(entry), detail: "Tính toán từ số liệu gốc đã xác minh" };
  }

  function renderVerifiedNumbers(vn, hasSufficient) {
    const rows = [];
    const exact = Array.isArray(vn?.exact) ? vn.exact : [];
    const derived = Array.isArray(vn?.derived) ? vn.derived : [];
    const unverified = Array.isArray(vn?.unverified) ? vn.unverified : [];
    const misattributed = Array.isArray(vn?.misattributed) ? vn.misattributed : [];

    exact.forEach((val) => {
      rows.push({ value: val, type: "exact", label: "exact", detail: "Khớp nguyên văn trong bảng nguồn" });
    });
    derived.forEach((raw) => {
      const parsed = splitDerivedEntry(raw);
      rows.push({ value: parsed.value, type: "derived", label: "derived", detail: parsed.detail });
    });
    unverified.forEach((val) => {
      rows.push({ value: val, type: "unverified", label: "unverified", detail: "Không tồn tại trong đoạn nguồn trích dẫn" });
    });
    misattributed.forEach((raw) => {
      const parsed = splitDerivedEntry(raw);
      rows.push({ value: parsed.value, type: "misattributed", label: "misattributed", detail: parsed.detail });
    });

    if (vn?.ok === true) {
      verifyOkBadge.className = "type-badge exact";
      verifyOkBadge.textContent = "ok = true";
    } else if (vn?.ok === false) {
      verifyOkBadge.className = "type-badge unverified";
      verifyOkBadge.textContent = "ok = false";
    } else {
      verifyOkBadge.className = "type-badge derived";
      verifyOkBadge.textContent = hasSufficient ? "n/a" : "early refusal";
    }

    if (rows.length === 0) {
      verifiedNumbersBody.innerHTML =
        '<p class="muted-note">' +
        (hasSufficient
          ? "Câu trả lời mang tính định tính (không chứa số liệu tài chính cần đối chiếu)."
          : "Hệ thống từ chối sớm trước bước kiểm chứng số liệu để đảm bảo 0 False Accept.") +
        "</p>";
      return;
    }

    let html =
      '<table class="num-table"><thead><tr>' +
      "<th>Giá trị</th><th>Loại</th><th>Chi tiết đối chiếu</th>" +
      "</tr></thead><tbody>";
    rows.forEach((r) => {
      html +=
        "<tr>" +
        '<td class="num-val">' + escapeHtml(r.value) + "</td>" +
        '<td><span class="type-badge ' + escapeHtml(r.type) + '">' + escapeHtml(r.label) + "</span></td>" +
        '<td class="num-detail">' + escapeHtml(r.detail) + "</td>" +
        "</tr>";
    });
    html += "</tbody></table>";
    verifiedNumbersBody.innerHTML = html;
  }

  function renderResult(question, data) {
    emptyState.classList.add("hidden");
    loadingSkeleton.classList.add("hidden");
    errorBanner.classList.add("hidden");
    resultSection.classList.remove("hidden");

    const reason = data.guardrail_reason || "";
    if (data.has_sufficient_context) {
      statusBadge.className = "status-badge verified";
      statusBadge.textContent = "✓ Verified · Đã kiểm chứng";
    } else if (reason === "scope_or_period_mismatch") {
      statusBadge.className = "status-badge scope";
      statusBadge.textContent = "⚠ Scope Mismatch · Lệch phạm vi / kỳ";
    } else {
      statusBadge.className = "status-badge refused";
      statusBadge.textContent = "✕ Refused · Guardrail từ chối";
    }

    if (reason) {
      reasonChip.textContent = "reason: " + reason;
      reasonChip.classList.remove("hidden");
    } else {
      reasonChip.classList.add("hidden");
    }

    questionEcho.textContent = question;
    questionEcho.title = question;
    answerBox.innerHTML = renderFormattedAnswer(data.answer);

    const citations = Array.isArray(data.citations) ? data.citations : [];
    citationCount.textContent = String(citations.length);
    if (citations.length === 0) {
      citationList.innerHTML =
        '<p class="muted-note">Không có trích dẫn nguồn (yêu cầu bị từ chối hoặc không đủ ngữ cảnh).</p>';
    } else {
      citationList.innerHTML = citations
        .map((c, idx) => {
          const score = typeof c.rerank_score === "number" ? c.rerank_score.toFixed(4) : "—";
          const openAttr = idx === 0 ? " open" : "";
          return (
            '<details class="citation-item"' + openAttr + ">" +
              "<summary>" +
                '<span class="cite-meta">' +
                  '<span class="cite-chevron" aria-hidden="true">▸</span>' +
                  "<span>[" + escapeHtml(c.source_file) + " | p." + escapeHtml(c.page) + " | " + escapeHtml(c.chunk_id) + "]</span>" +
                "</span>" +
                '<span class="score-pill">rerank ' + escapeHtml(score) + "</span>" +
              "</summary>" +
              '<div class="cite-source-body">' +
                renderSourceContent(c.text) +
              "</div>" +
            "</details>"
          );
        })
        .join("");
    }

    renderVerifiedNumbers(data.verified_numbers, Boolean(data.has_sufficient_context));

    const tel = data.telemetry || {};
    telLatency.textContent =
      typeof tel.latency_ms === "number" ? `${tel.latency_ms.toLocaleString("vi-VN")} ms` : "—";
    telTokens.textContent =
      typeof tel.total_tokens === "number" ? tel.total_tokens.toLocaleString("vi-VN") : "0";
    telCost.textContent =
      typeof tel.estimated_cost_usd === "number"
        ? `$${tel.estimated_cost_usd.toFixed(6)}`
        : "$0.000000";
    telTokenBreakdown.textContent = `prompt: ${tel.prompt_tokens ?? 0} · completion: ${tel.completion_tokens ?? 0}`;
  }

  // Never persist the API key in web storage. Forget older saved copies.
  try { sessionStorage.removeItem("vrag_api_key"); } catch (_) {}
  let currentKey = "";
  if (saveApiKeyBtn) {
    saveApiKeyBtn.addEventListener("click", () => {
      currentKey = apiKeyInput.value.trim();
      apiKeyInput.value = "";
      errorBanner.classList.add("hidden");
    });
  }

  async function runQuery(question) {
    const cleaned = (question || "").trim();
    if (!cleaned) return;

    errorBanner.classList.add("hidden");
    emptyState.classList.add("hidden");
    resultSection.classList.add("hidden");
    loadingSkeleton.classList.remove("hidden");

    submitBtn.disabled = true;
    submitBtn.classList.add("loading");
    submitBtnText.textContent = "Đang kiểm chứng…";

    try {
      const reqHeaders = { "Content-Type": "application/json", Accept: "application/json" };
      const apiKey = (apiKeyInput?.value || "").trim() || currentKey;
      if (apiKey) {
        reqHeaders["X-API-Key"] = apiKey;
      }
      const res = await fetch("/query", {
        redirect: "error",
        method: "POST",
        headers: reqHeaders,
        body: JSON.stringify({
          question: cleaned,
          min_rerank_score: Number(thresholdRange.value),
        }),
      });
      const payload = await res.json().catch(() => ({}));
      if (res.status === 401 && apiKeyBar) {
        apiKeyBar.classList.remove("hidden");
        apiKeyInput?.focus();
      }
      if (!res.ok) {
        throw new Error(payload.detail || "Lỗi máy chủ (HTTP " + res.status + ")");
      }
      renderResult(cleaned, payload);
    } catch (err) {
      loadingSkeleton.classList.add("hidden");
      errorBanner.textContent = "Không thể hoàn tất truy vấn: " + (err?.message || String(err));
      errorBanner.classList.remove("hidden");
    } finally {
      submitBtn.disabled = false;
      submitBtn.classList.remove("loading");
      submitBtnText.textContent = "Tra cứu & Kiểm chứng";
    }
  }

  queryForm.addEventListener("submit", (event) => {
    event.preventDefault();
    runQuery(questionInput.value);
  });

  // Enter submits, Shift+Enter inserts newline
  questionInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (!submitBtn.disabled && questionInput.value.trim()) {
        runQuery(questionInput.value);
      }
    }
  });

  // One-click preset buttons
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const q = btn.getAttribute("data-question") || "";
      questionInput.value = q;
      questionInput.focus();
      runQuery(q);
    });
  });

  loadHealth();
})();
