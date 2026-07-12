(() => {
  const $ = (id) => document.getElementById(id);

  const state = {
    mode: "read",
    prompts: [],
    idx: 0,
    mediaStream: null,
    recorder: null,
    chunks: [],
    blob: null,
    audioCtx: null,
    analyser: null,
    raf: 0,
    recording: false,
    startedAt: 0,
    timerRaf: 0,
    clientPending: 0,
    pollTimer: 0,
  };

  function setStatus(msg, kind = "") {
    const el = $("status");
    el.textContent = msg;
    el.className = "status" + (kind ? " " + kind : "");
  }

  function updatePendingBadge(n) {
    const el = $("statPending");
    if (!el) return;
    el.textContent = String(n);
    el.parentElement.classList.toggle("busy", n > 0);
  }

  async function refreshStats() {
    const res = await fetch("/api/stats");
    const data = await res.json();
    $("statCount").textContent = data.count;
    $("statMin").textContent = data.duration_min;
    updatePendingBadge(data.pending || 0);
    if (data.errors && data.errors.length) {
      const e = data.errors[0];
      setStatus(`后台保存失败：${e.text || e.uttr_id} — ${e.error || ""}`, "err");
    }
    return data;
  }

  function startPolling() {
    if (state.pollTimer) return;
    state.pollTimer = setInterval(async () => {
      const data = await refreshStats();
      if ((data.pending || 0) === 0 && state.clientPending === 0) {
        clearInterval(state.pollTimer);
        state.pollTimer = 0;
        await loadList();
      }
    }, 1200);
  }

  async function loadPrompts() {
    const res = await fetch("/api/prompts");
    const data = await res.json();
    state.prompts = data.items || [];
    // 从本地进度恢复
    const saved = Number(localStorage.getItem("pj_prompt_idx") || 0);
    state.idx = Math.min(Math.max(0, saved), Math.max(0, state.prompts.length - 1));
    renderPrompt();
  }

  function renderPrompt() {
    const box = $("promptBox");
    if (!state.prompts.length) {
      box.textContent = "暂无提示句。请编辑 annotator/prompts/default.txt";
      $("promptIdx").textContent = "0 / 0";
      return;
    }
    box.textContent = state.prompts[state.idx];
    $("promptIdx").textContent = `${state.idx + 1} / ${state.prompts.length}`;
    localStorage.setItem("pj_prompt_idx", String(state.idx));
  }

  function currentText() {
    if (state.mode === "read") {
      return state.prompts[state.idx] || "";
    }
    return $("freeText").value.trim();
  }

  function setMode(mode) {
    state.mode = mode;
    document.querySelectorAll(".tab").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.mode === mode);
    });
    $("readPane").classList.toggle("hidden", mode !== "read");
    $("freePane").classList.toggle("hidden", mode !== "free");
    $("scene").value = mode === "read" ? "read" : "dialogue";
  }

  function drawMeter() {
    const canvas = $("meter");
    const ctx = canvas.getContext("2d");
    const { width, height } = canvas;
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#0f221b";
    ctx.fillRect(0, 0, width, height);

    if (!state.analyser) {
      ctx.fillStyle = "#1f6b4f";
      ctx.fillRect(0, height / 2 - 1, width, 2);
      return;
    }

    const buf = new Uint8Array(state.analyser.fftSize);
    state.analyser.getByteTimeDomainData(buf);
    ctx.strokeStyle = "#3dcaa8";
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < buf.length; i++) {
      const x = (i / (buf.length - 1)) * width;
      const v = buf[i] / 128;
      const y = (v * height) / 2;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    state.raf = requestAnimationFrame(drawMeter);
  }

  function updateTimer() {
    if (!state.recording) return;
    const sec = (performance.now() - state.startedAt) / 1000;
    const m = String(Math.floor(sec / 60)).padStart(2, "0");
    const s = String(Math.floor(sec % 60)).padStart(2, "0");
    $("timer").textContent = `${m}:${s}`;
    state.timerRaf = requestAnimationFrame(updateTimer);
  }

  async function ensureMic() {
    if (state.mediaStream) return state.mediaStream;
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        channelCount: 1,
      },
    });
    state.mediaStream = stream;
    state.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const source = state.audioCtx.createMediaStreamSource(stream);
    state.analyser = state.audioCtx.createAnalyser();
    state.analyser.fftSize = 2048;
    source.connect(state.analyser);
    drawMeter();
    return stream;
  }

  function pickMime() {
    const candidates = [
      "audio/webm;codecs=opus",
      "audio/webm",
      "audio/ogg;codecs=opus",
      "audio/mp4",
    ];
    for (const t of candidates) {
      if (window.MediaRecorder && MediaRecorder.isTypeSupported(t)) return t;
    }
    return "";
  }

  async function startRec() {
    try {
      const stream = await ensureMic();
      if (state.audioCtx?.state === "suspended") await state.audioCtx.resume();
      state.chunks = [];
      state.blob = null;
      const mime = pickMime();
      state.recorder = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
      state.recorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) state.chunks.push(e.data);
      };
      state.recorder.onstop = () => {
        state.blob = new Blob(state.chunks, { type: state.recorder.mimeType || "audio/webm" });
        $("btnPlay").disabled = false;
        $("btnSave").disabled = false;
        $("btnDiscard").disabled = false;
        setStatus(`录音完成 ${(state.blob.size / 1024).toFixed(1)} KB，可保存后继续下一句`);
      };
      state.recorder.start(200);
      state.recording = true;
      state.startedAt = performance.now();
      updateTimer();
      $("btnRec").textContent = "停止";
      $("btnRec").classList.add("recording");
      $("btnPlay").disabled = true;
      $("btnSave").disabled = true;
      $("btnDiscard").disabled = true;
      setStatus("录音中… 用浦江话说");
    } catch (err) {
      console.error(err);
      setStatus("无法打开麦克风：" + err.message, "err");
    }
  }

  function stopRec() {
    if (!state.recorder || state.recorder.state === "inactive") return;
    state.recorder.stop();
    state.recording = false;
    cancelAnimationFrame(state.timerRaf);
    $("btnRec").textContent = "开始录音";
    $("btnRec").classList.remove("recording");
  }

  /** 清空当前录音缓冲，不显示「已丢弃」 */
  function resetCapture(statusMsg) {
    state.blob = null;
    state.chunks = [];
    $("btnPlay").disabled = true;
    $("btnSave").disabled = true;
    $("btnDiscard").disabled = true;
    $("timer").textContent = "00:00";
    if (statusMsg) setStatus(statusMsg, "ok");
  }

  function discard() {
    resetCapture("已丢弃，可重新录");
    $("status").className = "status";
  }

  function advancePrompt() {
    if (state.mode === "read" && state.prompts.length) {
      if (state.idx < state.prompts.length - 1) {
        state.idx += 1;
      }
      renderPrompt();
    }
    if (state.mode === "free") $("freeText").value = "";
  }

  function play() {
    if (!state.blob) return;
    const url = URL.createObjectURL(state.blob);
    const audio = new Audio(url);
    audio.onended = () => URL.revokeObjectURL(url);
    audio.play();
  }

  async function saveSpeaker() {
    const fd = new FormData();
    fd.append("speaker_id", $("speaker").value.trim());
    fd.append("gender", $("gender").value);
    fd.append("age_group", $("age").value);
    fd.append("town", $("town").value.trim());
    fd.append("notes", "");
    const res = await fetch("/api/speakers", { method: "POST", body: fd });
    if (!res.ok) {
      const t = await res.text();
      setStatus("保存说话人失败：" + t, "err");
      return;
    }
    setStatus("说话人信息已保存", "ok");
  }

  function detailFromError(data, fallback) {
    if (!data) return fallback;
    if (typeof data.detail === "string") return data.detail;
    if (Array.isArray(data.detail)) {
      return data.detail.map((x) => x.msg || JSON.stringify(x)).join("; ");
    }
    return fallback;
  }

  /** 异步入队：立刻清空并跳下一句，后台上传转码 */
  function save() {
    const text = currentText();
    if (!text) {
      setStatus(state.mode === "read" ? "没有提示句可保存" : "请先填写普通话转写", "err");
      return;
    }
    if (!state.blob) {
      setStatus("没有可保存的录音", "err");
      return;
    }

    const blob = state.blob;
    const fd = new FormData();
    fd.append("audio", blob, "rec.webm");
    fd.append("speaker", $("speaker").value.trim());
    fd.append("text", text);
    fd.append("scene", $("scene").value);
    fd.append("mode", state.mode);
    fd.append("noisy", $("noisy").checked ? "true" : "false");

    // 立刻让出界面，可录下一句
    advancePrompt();
    resetCapture("已提交后台保存，可直接录下一句");
    state.clientPending += 1;
    updatePendingBadge(state.clientPending);
    startPolling();

    fetch("/api/save", { method: "POST", body: fd })
      .then(async (res) => {
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(detailFromError(data, res.statusText));
        }
        state.clientPending = Math.max(0, state.clientPending - 1);
        setStatus(`已入队：${(data.item && data.item.text) || text}`, "ok");
        await refreshStats();
      })
      .catch((err) => {
        state.clientPending = Math.max(0, state.clientPending - 1);
        setStatus("保存失败：" + err.message + "（可回到上一句重录）", "err");
        updatePendingBadge(state.clientPending);
      });
  }

  async function loadList() {
    const res = await fetch("/api/recordings?limit=40");
    const data = await res.json();
    const root = $("recList");
    root.innerHTML = "";
    if (!data.items.length) {
      root.innerHTML = '<p class="meta">还没有录音。录几条就会出现在这里。</p>';
      return;
    }
    for (const item of data.items) {
      const el = document.createElement("div");
      el.className = "rec-item";
      const [speaker, fname] = item.file.split("/");
      el.innerHTML = `
        <div>
          <div><strong>${item.text}</strong></div>
          <div class="meta">${item.speaker} · ${item.duration}s · ${item.scene} · ${item.created_at || ""}</div>
          <audio controls preload="none" src="/api/audio/${speaker}/${fname}"></audio>
          <textarea data-id="${item.uttr_id}">${item.text}</textarea>
        </div>
        <div class="ops">
          <button type="button" class="ghost btn-edit">改文本</button>
          <button type="button" class="danger ghost btn-del">删除</button>
        </div>`;
      el.querySelector(".btn-edit").onclick = async () => {
        const t = el.querySelector("textarea").value.trim();
        const fd = new FormData();
        fd.append("uttr_id", item.uttr_id);
        fd.append("text", t);
        const r = await fetch("/api/update_text", { method: "POST", body: fd });
        if (!r.ok) setStatus("修改失败", "err");
        else setStatus("文本已更新", "ok");
        await loadList();
      };
      el.querySelector(".btn-del").onclick = async () => {
        if (!confirm("确认删除这条录音？")) return;
        const fd = new FormData();
        fd.append("uttr_id", item.uttr_id);
        const r = await fetch("/api/delete", { method: "POST", body: fd });
        if (!r.ok) setStatus("删除失败", "err");
        else setStatus("已删除", "ok");
        await refreshStats();
        await loadList();
      };
      root.appendChild(el);
    }
  }

  $("btnRec").onclick = () => {
    if (state.recording) stopRec();
    else startRec();
  };
  $("btnPlay").onclick = play;
  $("btnSave").onclick = save;
  $("btnDiscard").onclick = discard;
  $("btnSaveSpeaker").onclick = saveSpeaker;
  $("btnRefresh").onclick = async () => {
    await refreshStats();
    await loadList();
  };
  $("btnPrev").onclick = () => {
    if (!state.prompts.length) return;
    state.idx = (state.idx - 1 + state.prompts.length) % state.prompts.length;
    renderPrompt();
  };
  $("btnNext").onclick = () => {
    if (!state.prompts.length) return;
    state.idx = (state.idx + 1) % state.prompts.length;
    renderPrompt();
  };
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.onclick = () => setMode(btn.dataset.mode);
  });

  // 快捷键：空格开始/停止，Enter 保存（不在输入框时）
  document.addEventListener("keydown", (e) => {
    const tag = (e.target && e.target.tagName) || "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (e.code === "Space") {
      e.preventDefault();
      if (state.recording) stopRec();
      else startRec();
    } else if (e.code === "Enter") {
      e.preventDefault();
      if (!state.recording && state.blob) save();
    }
  });

  loadPrompts();
  refreshStats();
  loadList();
  setStatus("就绪：录音 → 停止 → 保存（立即下一条）· 空格开停 · Enter 保存");
})();
