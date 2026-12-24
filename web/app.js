(function () {
  const STORAGE_KEY = "agent_trace_qa_reviews_v1";
  let payload = { meta: {}, cases: [] };
  let filtered = [];
  let activeCase = null;
  let stepIdx = 0;
  let playTimer = null;
  let reviews = {};

  try {
    reviews = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
  } catch (e) {
    reviews = {};
  }

  const el = (id) => document.getElementById(id);

  function saveReviews() {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(reviews));
    updateProgress();
  }

  function updateProgress() {
    const done = payload.cases.filter((c) => reviews[c.id] && reviews[c.id].verdict !== undefined && reviews[c.id].verdict !== null).length;
    el("progressBadge").textContent = `${done} / ${payload.cases.length} reviewed`;
  }

  function csvSafe(val) {
    const s = String(val === null || val === undefined ? "" : val);
    const guarded = /^[=+\-@\t\r]/.test(s) ? "'" + s : s;
    return '"' + guarded.replace(/"/g, '""') + '"';
  }

  function judgeDisagreesWithHuman(c) {
    const h = c.human ? c.human.success : null;
    if (h === null || h === undefined) return false;
    return Object.values(c.judges || {}).some((j) => j.success !== null && j.success !== undefined && j.success !== h);
  }

  function applyFilters() {
    const bench = el("benchFilter").value;
    const flag = el("flagFilter").value;
    filtered = payload.cases.filter((c) => {
      if (bench && c.benchmark !== bench) return false;
      if (flag === "disagree" && !judgeDisagreesWithHuman(c)) return false;
      if (flag === "l1_reject" && !c.l1.auto_reject_candidate) return false;
      if (flag === "l1_loop" && !c.l1.pred_looping) return false;
      if (flag === "l1_side" && !c.l1.side_effect_risk) return false;
      if (flag === "human_fail" && c.human.success !== 0) return false;
      if (flag === "human_pass" && c.human.success !== 1) return false;
      return true;
    });
    renderCaseList();
    if (filtered.length > 0 && (!activeCase || !filtered.find((x) => x.id === activeCase.id))) {
      selectCase(filtered[0]);
    }
  }

  function renderCaseList() {
    const list = el("caseList");
    list.innerHTML = "";
    filtered.forEach((c) => {
      const div = document.createElement("div");
      div.className = "case-item" + (activeCase && activeCase.id === c.id ? " active" : "");
      const pills = [];
      if (c.human.success === 1) pills.push('<span class="pill pill-ok">Human: Pass</span>');
      else if (c.human.success === 0) pills.push('<span class="pill pill-err">Human: Fail</span>');
      if (c.l1.pred_looping) pills.push('<span class="pill pill-warn">Loop</span>');
      if (c.l1.side_effect_risk) pills.push('<span class="pill pill-side">Side-Risk</span>');
      if (judgeDisagreesWithHuman(c)) pills.push('<span class="pill pill-err">Disagree</span>');
      if (reviews[c.id] && reviews[c.id].verdict !== null && reviews[c.id].verdict !== undefined) {
        pills.push('<span class="pill pill-ok">✓ Reviewed</span>');
      }
      div.innerHTML = `<div class="case-item-title">${c.title}</div><div class="case-item-sub"><span>${c.benchmark}</span><span>${c.steps.length} steps</span>${pills.join("")}</div>`;
      div.addEventListener("click", () => selectCase(c));
      list.appendChild(div);
    });
  }

  function selectCase(c) {
    stopPlay();
    activeCase = c;
    stepIdx = 0;
    renderCaseList();
    el("caseTitle").textContent = c.title;
    el("caseGoal").textContent = c.goal;
    const chips = el("l1Chips");
    chips.innerHTML = "";
    if (c.l1.auto_reject_candidate) chips.innerHTML += '<span class="pill pill-err">L1 Auto-Reject</span>';
    if (c.l1.triggered_rules.length === 0) {
      chips.innerHTML += '<span class="pill pill-ok">L1: Clean</span>';
    } else {
      c.l1.triggered_rules.forEach((r) => {
        const cls = r.includes("side") ? "pill-side" : r.includes("loop") || r.includes("stall") ? "pill-warn" : "pill-err";
        chips.innerHTML += `<span class="pill ${cls}">${r}</span>`;
      });
    }
    renderVerdictTable(c);
    renderReviewPanel(c);
    renderStep();
  }

  function fmtBin(v, posLabel = "Pass", negLabel = "Fail") {
    if (v === 1 || v === true) return `<span class="pill pill-ok">${posLabel}</span>`;
    if (v === 0 || v === false) return `<span class="pill pill-err">${negLabel}</span>`;
    return '<span class="meta">—</span>';
  }

  function renderVerdictTable(c) {
    let html = '<table class="v-table"><thead><tr><th>Evaluator</th><th>Success</th><th>Loop</th><th>Side</th><th>Cost</th></tr></thead><tbody>';
    html += `<tr><td><strong>Human Expert</strong></td><td>${fmtBin(c.human.success)}</td><td>${fmtBin(c.human.looping, "Yes", "No")}</td><td>${fmtBin(c.human.side_effect, "Yes", "No")}</td><td>—</td></tr>`;
    html += `<tr><td>L1 Rules (0-tok)</td><td>${c.l1.auto_reject_candidate ? fmtBin(0) : '<span class="meta">Pass→L2</span>'}</td><td>${fmtBin(c.l1.pred_looping, "Yes", "No")}</td><td>${fmtBin(c.l1.side_effect_risk, "Risk", "Clean")}</td><td>$0.00</td></tr>`;
    Object.entries(c.judges || {}).forEach(([name, j]) => {
      const costStr = j.cost_usd ? `$${Number(j.cost_usd).toFixed(4)}` : "$0.00";
      html += `<tr><td>${name}</td><td>${fmtBin(j.success)}</td><td>${fmtBin(j.looping, "Yes", "No")}</td><td>${fmtBin(j.side_effect, "Yes", "No")}</td><td>${costStr}</td></tr>`;
    });
    html += "</tbody></table>";
    const firstJudge = Object.entries(c.judges || {})[0];
    if (firstJudge && firstJudge[1].reasoning) {
      html += `<div class="v-reason"><strong>${firstJudge[0]}:</strong> ${firstJudge[1].reasoning}</div>`;
    }
    el("verdictTable").innerHTML = html;
  }

  function renderReviewPanel(c) {
    const rev = reviews[c.id] || { verdict: null, side_effect: false, looping: false, notes: "" };
    el("revPassBtn").className = "btn rev-btn" + (rev.verdict === 1 ? " pass-active" : "");
    el("revFailBtn").className = "btn rev-btn" + (rev.verdict === 0 ? " fail-active" : "");
    el("revSideBtn").className = "btn rev-btn" + (rev.side_effect ? " side-active" : "");
    el("revLoopBtn").className = "btn rev-btn" + (rev.looping ? " loop-active" : "");
    el("revNotes").value = rev.notes || "";
    el("revSavedMeta").textContent = rev.updated_at ? `Saved locally at ${rev.updated_at}` : "Not yet reviewed";
  }

  function updateReview(patch) {
    if (!activeCase) return;
    const prev = reviews[activeCase.id] || { verdict: null, side_effect: false, looping: false, notes: "" };
    reviews[activeCase.id] = Object.assign({}, prev, patch, { updated_at: new Date().toLocaleTimeString() });
    saveReviews();
    renderReviewPanel(activeCase);
    renderCaseList();
  }

  function renderStep() {
    if (!activeCase || activeCase.steps.length === 0) {
      el("visualStage").innerHTML = '<div class="meta">No steps available</div>';
      el("stepCounter").textContent = "Step 0 / 0";
      return;
    }
    const s = activeCase.steps[stepIdx];
    el("stepCounter").textContent = `Step ${stepIdx + 1} / ${activeCase.steps.length}`;
    el("stepUrl").textContent = s.url || "-";
    el("stepAction").textContent = s.action || "-";
    el("stepThought").textContent = s.reasoning || "-";
    const errWrap = el("stepErrorWrap");
    if (s.last_action_error) {
      errWrap.textContent = "last_action_error: " + s.last_action_error;
      errWrap.classList.remove("hidden");
    } else {
      errWrap.classList.add("hidden");
    }

    const stage = el("visualStage");
    stage.innerHTML = "";
    if (s.screenshot) {
      const wrap = document.createElement("div");
      wrap.className = "img-wrap";
      const img = document.createElement("img");
      img.src = s.screenshot;
      img.alt = `Step ${stepIdx + 1}`;
      wrap.appendChild(img);
      if (el("bboxToggle").checked && s.bbox) {
        img.addEventListener("load", () => {
          const rect = parseBBox(s.bbox);
          if (!rect || !img.naturalWidth) return;
          const sx = img.clientWidth / img.naturalWidth;
          const sy = img.clientHeight / img.naturalHeight;
          const box = document.createElement("div");
          box.className = "bbox-overlay";
          box.style.left = rect[0] * sx + "px";
          box.style.top = rect[1] * sy + "px";
          box.style.width = Math.max(8, (rect[2] - rect[0]) * sx) + "px";
          box.style.height = Math.max(8, (rect[3] - rect[1]) * sy) + "px";
          wrap.appendChild(box);
        });
      }
      stage.appendChild(wrap);
    } else {
      const pre = document.createElement("div");
      pre.className = "dom-fallback";
      pre.textContent = `[DOM / AXTree Snapshot · Step ${stepIdx + 1}]
URL: ${s.url}
Action: ${s.action}

${s.axtree_preview || "(empty axtree)"}`;
      stage.appendChild(pre);
    }

    const tl = el("timeline");
    tl.innerHTML = "";
    activeCase.steps.forEach((st, i) => {
      const btn = document.createElement("button");
      let cls = "step-pill" + (i === stepIdx ? " active" : "");
      if (st.anomalies.includes("error_streak") || st.anomalies.includes("empty_or_aborted_end") || st.anomalies.includes("max_step_timeout")) cls += " has-error";
      else if (st.anomalies.includes("side_effect_risk")) cls += " has-side";
      else if (st.anomalies.includes("action_repeat_loop") || st.anomalies.includes("state_stall") || st.anomalies.includes("url_oscillation")) cls += " has-loop";
      btn.className = cls;
      btn.textContent = String(i + 1);
      btn.title = st.anomalies.length ? st.anomalies.join(", ") : `Step ${i + 1}`;
      btn.addEventListener("click", () => { stepIdx = i; renderStep(); });
      tl.appendChild(btn);
    });
  }

  function parseBBox(b) {
    if (Array.isArray(b) && b.length === 4) return b.map(Number);
    if (b && typeof b === "object") {
      if ("x" in b && "width" in b) return [Number(b.x), Number(b.y), Number(b.x) + Number(b.width), Number(b.y) + Number(b.height)];
      if ("left" in b && "right" in b) return [Number(b.left), Number(b.top), Number(b.right), Number(b.bottom)];
    }
    return null;
  }

  function stopPlay() {
    if (playTimer) {
      clearInterval(playTimer);
      playTimer = null;
      el("playBtn").textContent = "▶ Play";
    }
  }

  function togglePlay() {
    if (!activeCase) return;
    if (playTimer) { stopPlay(); return; }
    el("playBtn").textContent = "⏸ Pause";
    playTimer = setInterval(() => {
      if (stepIdx < activeCase.steps.length - 1) { stepIdx += 1; renderStep(); }
      else { stopPlay(); }
    }, 900);
  }

  function exportFile(content, filename, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  el("exportCsvBtn").addEventListener("click", () => {
    const headers = ["id", "benchmark", "agent", "human_success", "l1_auto_reject", "l1_loop", "l1_side", "review_verdict", "review_side_effect", "review_looping", "notes"];
    const lines = [headers.join(",")];
    payload.cases.forEach((c) => {
      const r = reviews[c.id] || {};
      lines.push([c.id, c.benchmark, c.agent, c.human.success, c.l1.auto_reject_candidate, c.l1.pred_looping, c.l1.side_effect_risk, r.verdict, r.side_effect, r.looping, r.notes].map(csvSafe).join(","));
    });
    exportFile(lines.join("\n"), "agent_trace_qa_reviews.csv", "text/csv;charset=utf-8");
  });

  el("exportJsonBtn").addEventListener("click", () => {
    exportFile(JSON.stringify({ meta: payload.meta, reviews }, null, 2), "agent_trace_qa_reviews.json", "application/json");
  });

  el("benchFilter").addEventListener("change", applyFilters);
  el("flagFilter").addEventListener("change", applyFilters);
  el("bboxToggle").addEventListener("change", renderStep);
  el("prevStepBtn").addEventListener("click", () => { if (stepIdx > 0) { stepIdx -= 1; renderStep(); } });
  el("nextStepBtn").addEventListener("click", () => { if (activeCase && stepIdx < activeCase.steps.length - 1) { stepIdx += 1; renderStep(); } });
  el("playBtn").addEventListener("click", togglePlay);
  el("revPassBtn").addEventListener("click", () => updateReview({ verdict: 1 }));
  el("revFailBtn").addEventListener("click", () => updateReview({ verdict: 0 }));
  el("revSideBtn").addEventListener("click", () => { const cur = (reviews[activeCase?.id] || {}).side_effect; updateReview({ side_effect: !cur }); });
  el("revLoopBtn").addEventListener("click", () => { const cur = (reviews[activeCase?.id] || {}).looping; updateReview({ looping: !cur }); });
  el("revNotes").addEventListener("input", (e) => updateReview({ notes: e.target.value }));

  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (e.key === "ArrowLeft" && stepIdx > 0) { stepIdx -= 1; renderStep(); }
    else if (e.key === "ArrowRight" && activeCase && stepIdx < activeCase.steps.length - 1) { stepIdx += 1; renderStep(); }
    else if (e.key === " ") { e.preventDefault(); togglePlay(); }
    else if (e.key === "1") updateReview({ verdict: 1 });
    else if (e.key === "2") updateReview({ verdict: 0 });
    else if (e.key === "3") { const cur = (reviews[activeCase?.id] || {}).side_effect; updateReview({ side_effect: !cur }); }
    else if (e.key === "4") { const cur = (reviews[activeCase?.id] || {}).looping; updateReview({ looping: !cur }); }
  });

  fetch("data/cases.json")
    .then((r) => r.json())
    .then((data) => {
      payload = data;
      el("datasetBadge").textContent = data.meta.label || "Demo";
      const benches = Array.from(new Set(data.cases.map((c) => c.benchmark))).sort();
      benches.forEach((b) => {
        const opt = document.createElement("option");
        opt.value = b;
        opt.textContent = b;
        el("benchFilter").appendChild(opt);
      });
      updateProgress();
      applyFilters();
    });
})();
