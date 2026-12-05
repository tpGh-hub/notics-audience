const tabBtns = document.querySelectorAll(".tab-btn");
const views = {
  dashboard: document.getElementById("view-dashboard"),
  billboard: document.getElementById("view-billboard"),
};

tabBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    tabBtns.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const target = btn.dataset.tab;
    Object.entries(views).forEach(([k, el]) => {
      el.classList.toggle("active", k === target);
    });
    if (target === "dashboard" && typeof drawFrameline === "function") {
      drawFrameline(lastFramelineData);
    }
  });
});

document.getElementById("btn-fullscreen").addEventListener("click", () => {
  const stage = document.getElementById("billboard-stage");
  if (!document.fullscreenElement) {
    stage.requestFullscreen?.();
  } else {
    document.exitFullscreen?.();
  }
});

const sourceFeedback = document.getElementById("source-feedback");
function setSourceFeedback(msg, isError = false) {
  sourceFeedback.textContent = msg;
  sourceFeedback.classList.toggle("error", isError);
}

const mjpegImg = document.getElementById("mjpeg-stream");
function attachMjpegStream() {
  mjpegImg.src = `/api/stream.mjpeg?t=${Date.now()}`;
}
mjpegImg.addEventListener("error", () => {
  setTimeout(attachMjpegStream, 1500);
});

async function patchConfig(body) {
  try {
    const res = await fetch("/api/config", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (res.ok) {
      const cfg = await res.json();
      updatePrivacyPill(cfg.privacy_blur);
      setSourceFeedback(`Active source: ${cfg.source}`);
      return true;
    }
    const errBody = await res.json().catch(() => ({}));
    setSourceFeedback(errBody.detail || `Config rejected (HTTP ${res.status})`, true);
    await initConfig();
    return false;
  } catch (err) {
    console.error("Config update failed", err);
    setSourceFeedback("Network error updating config", true);
    return false;
  }
}

function updatePrivacyPill(enabled) {
  const pill = document.getElementById("privacy-pill");
  pill.textContent = tr(enabled ? "privacy.on" : "privacy.off");
}

const ctrlPrivacy = document.getElementById("ctrl-privacy");
const ctrlEnhancer = document.getElementById("ctrl-enhancer");
const ctrlDarken = document.getElementById("ctrl-darken");
const ctrlCooldown = document.getElementById("ctrl-cooldown");
const ctrlUpload = document.getElementById("ctrl-upload");
const ctrlSourceUrl = document.getElementById("ctrl-source-url");
const playerBar = document.getElementById("video-player-bar");
const seekSlider = document.getElementById("video-seek");
const btnPlayPause = document.getElementById("btn-play-pause");
const videoTimeEl = document.getElementById("video-time");
const ctrlSpeed = document.getElementById("ctrl-speed");
const ctrlLoop = document.getElementById("ctrl-loop");

let isDraggingSeek = false;
let currentIsVideoFile = false;

function formatTime(sec) {
  const s = Math.max(0, Math.floor(Number(sec) || 0));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

async function sendVideoControl(payload) {
  try {
    const res = await fetch("/api/video/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      const telemetry = await res.json();
      updateTelemetry(telemetry);
    }
  } catch (err) {
    console.error("Video control failed", err);
  }
}

seekSlider.addEventListener("pointerdown", () => { isDraggingSeek = true; });
seekSlider.addEventListener("input", () => {
  isDraggingSeek = true;
  videoTimeEl.textContent = `${formatTime(seekSlider.value)} / ${formatTime(seekSlider.max)}`;
});
seekSlider.addEventListener("change", async () => {
  await sendVideoControl({ action: "seek", position_sec: Number(seekSlider.value) });
  isDraggingSeek = false;
});

btnPlayPause.addEventListener("click", () => sendVideoControl({ action: "toggle" }));
document.getElementById("btn-back-5").addEventListener("click", () =>
  sendVideoControl({ action: "step_back", delta_sec: 5.0 })
);
document.getElementById("btn-fwd-5").addEventListener("click", () =>
  sendVideoControl({ action: "step_forward", delta_sec: 5.0 })
);
ctrlSpeed.addEventListener("change", () =>
  sendVideoControl({ action: "set_speed", speed: Number(ctrlSpeed.value) })
);
ctrlLoop.addEventListener("change", () =>
  sendVideoControl({ action: "set_loop", loop: ctrlLoop.checked })
);
document.getElementById("stream-frame").addEventListener("click", () => {
  if (currentIsVideoFile) {
    sendVideoControl({ action: "toggle" });
  }
});

ctrlPrivacy.addEventListener("change", () => patchConfig({ privacy_blur: ctrlPrivacy.checked }));
ctrlEnhancer.addEventListener("change", () => patchConfig({ enhancer_mode: ctrlEnhancer.value }));
ctrlDarken.addEventListener("input", () => {
  document.getElementById("darken-val").textContent = Number(ctrlDarken.value).toFixed(2);
});
ctrlDarken.addEventListener("change", () => patchConfig({ demo_darken_factor: Number(ctrlDarken.value) }));
ctrlCooldown.addEventListener("change", () => patchConfig({ min_display_sec: Number(ctrlCooldown.value) }));

ctrlUpload.addEventListener("change", () => {
  const file = ctrlUpload.files?.[0];
  document.getElementById("upload-filename").textContent = file ? file.name : "Choose video (.mp4)...";
});

document.getElementById("btn-webcam").addEventListener("click", async () => {
  setSourceFeedback("Switching to Live Webcam (0)...");
  if (await patchConfig({ source: 0 })) {
    attachMjpegStream();
  }
});

document.getElementById("btn-stop-source").addEventListener("click", async () => {
  try {
    const res = await fetch("/api/source/stop", { method: "POST" });
    if (res.ok) {
      setSourceFeedback("Camera / source stopped.");
      attachMjpegStream();
    } else {
      setSourceFeedback(`Failed to stop camera (HTTP ${res.status})`, true);
    }
  } catch (err) {
    console.error("Stop source failed", err);
    setSourceFeedback("Network error stopping camera", true);
  }
});

document.getElementById("btn-apply-source").addEventListener("click", async () => {
  const raw = ctrlSourceUrl.value.trim();
  if (!raw) {
    setSourceFeedback("Enter a video path, RTSP/HTTP URL, or webcam index.", true);
    return;
  }
  const sourceVal = /^\d+$/.test(raw) ? Number(raw) : raw;
  setSourceFeedback(`Switching source to ${raw}...`);
  if (await patchConfig({ source: sourceVal })) {
    attachMjpegStream();
  }
});

document.getElementById("btn-upload").addEventListener("click", async () => {
  const file = ctrlUpload.files?.[0];
  if (!file) {
    setSourceFeedback("Please select a video file first.", true);
    return;
  }
  const form = new FormData();
  form.append("file", file);
  setSourceFeedback(`Uploading ${file.name} and starting live analysis...`);
  try {
    const res = await fetch("/api/upload-video", { method: "POST", body: form });
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      setSourceFeedback(errBody.detail || `Upload failed (HTTP ${res.status})`, true);
      return;
    }
    const data = await res.json();
    ctrlSourceUrl.value = data.source;
    setSourceFeedback(`Analyzing uploaded video: ${data.filename}`);
    attachMjpegStream();
  } catch (err) {
    console.error("Upload failed", err);
    setSourceFeedback("Upload error — check server connection.", true);
  }
});

function renderBars(containerId, counts, keys, labelPrefix) {
  const el = document.getElementById(containerId);
  const total = Math.max(1, Object.values(counts).reduce((a, b) => a + b, 0));
  const shown = counts.unknown ? keys.concat("unknown") : keys;
  el.innerHTML = shown
    .map((k) => {
      const val = counts[k] || 0;
      const pct = Math.round((val / total) * 100);
      return `
        <div class="bar-row">
          <div class="bar-head"><span>${tr(labelPrefix + k)}</span><span>${val} (${pct}%)</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
        </div>`;
    })
    .join("");
}

function updateTelemetry(t) {
  currentIsVideoFile = Boolean(t.is_video_file);
  playerBar.classList.toggle("hidden", !currentIsVideoFile);
  if (currentIsVideoFile) {
    const dur = Math.max(0, Number(t.video_duration_sec) || 0);
    const pos = Math.max(0, Math.min(dur, Number(t.video_position_sec) || 0));
    seekSlider.max = dur > 0 ? dur.toFixed(1) : "1";
    if (!isDraggingSeek) {
      seekSlider.value = pos.toFixed(1);
      videoTimeEl.textContent = `${formatTime(pos)} / ${formatTime(dur)}`;
    }
    btnPlayPause.textContent = t.video_paused || t.status === "end_of_stream" ? "Play" : "Pause";
    if (t.playback_speed !== undefined) {
      ctrlSpeed.value = String(t.playback_speed);
    }
    if (t.loop_video !== undefined) {
      ctrlLoop.checked = Boolean(t.loop_video);
    }
  }

  const avgFps = Number(t.avg_fps ?? 0);
  const lowFps = Number(t.low_1_pct_fps ?? 0);
  const frameMs = Number(t.frame_time_ms ?? 0);
  document.getElementById("pipeline-status").textContent =
    `status: ${t.status} · ${t.fps} FPS (avg ${avgFps.toFixed(1)} · 1% low ${lowFps.toFixed(1)})`;

  document.getElementById("perf-cur-fps").textContent = `${Number(t.fps ?? 0).toFixed(1)}`;
  document.getElementById("perf-avg-fps").textContent = `${avgFps.toFixed(1)}`;
  document.getElementById("perf-low-fps").textContent = `${lowFps.toFixed(1)}`;
  document.getElementById("perf-frame-ms").textContent = `${frameMs.toFixed(1)} ms`;
  document.getElementById("hud-fps").textContent = `${Number(t.fps ?? 0).toFixed(1)}`;
  document.getElementById("hud-avg-fps").textContent = `${avgFps.toFixed(1)}`;
  document.getElementById("hud-low-fps").textContent = `${lowFps.toFixed(1)}`;
  document.getElementById("hud-ms").textContent = `${frameMs.toFixed(1)} ms`;
  const lowChip = document.getElementById("perf-low-chip");
  lowChip.classList.remove("good", "warn", "bad");
  if (avgFps > 0) {
    const ratio = lowFps / avgFps;
    lowChip.classList.add(ratio >= 0.7 ? "good" : ratio >= 0.45 ? "warn" : "bad");
  }
  drawFrameline(t.frame_times_ms || []);
  document.getElementById("kpi-active").textContent = t.active_count;
  document.getElementById("kpi-unique").textContent = t.unique_visitors_total;
  document.getElementById("kpi-dwell").textContent = `${t.avg_dwell_sec.toFixed(1)}s`;
  document.getElementById("kpi-attention").textContent = `${Math.round(t.attention_rate * 100)}%`;
  document.getElementById("enhancer-used").textContent = `enhancer: ${t.enhancer_mode_used}`;

  const lightPill = document.getElementById("light-pill");
  lightPill.textContent = `Lum: ${t.luminance.toFixed(0)} ${tr(t.is_low_light ? "lum.low" : "lum.normal")}`;
  lightPill.classList.toggle("dark", t.is_low_light);

  const healthPill = document.getElementById("health-pill");
  const health = t.health || "ok";
  healthPill.textContent = `${tr("health." + health)} · ${Math.round((t.frame_quality ?? 1) * 100)}%`;
  healthPill.title = (t.conditions || []).join(", ");
  healthPill.classList.toggle("degraded", health === "degraded");
  healthPill.classList.toggle("unreliable", health === "unreliable");

  renderBars("age-bars", t.age_bucket_counts || {}, ["child", "teen", "young_adult", "adult", "senior"], "bucket.");
  renderBars("gender-bars", t.gender_counts || {}, ["female", "male"], "gender.");

  if (t.current_ad) {
    document.getElementById("dash-ad-segment").textContent = t.current_ad.segment;
    document.getElementById("dash-ad-reason").textContent = `${t.current_ad.title} — ${t.ad_reason}`;

    const bbImg = document.getElementById("billboard-img");
    if (!bbImg.src.endsWith(t.current_ad.media_url)) {
      bbImg.src = t.current_ad.media_url;
    }
    document.getElementById("bb-segment").textContent = t.current_ad.segment;
    document.getElementById("bb-title").textContent = t.current_ad.title;
    document.getElementById("bb-reason").textContent = t.ad_reason;
    document.getElementById("bb-audience").textContent = `${t.active_count} active · ${Math.round(t.attention_rate * 100)}% attention`;
  }

  const histEl = document.getElementById("ad-history");
  histEl.innerHTML = (t.ad_history || [])
    .slice(0, 8)
    .map((h) => `<li><strong>${h.segment}</strong> · ${h.reason}</li>`)
    .join("");
}

async function initConfig() {
  try {
    const res = await fetch("/api/config");
    if (!res.ok) return;
    const cfg = await res.json();
    setLanguage(cfg.language);
    ctrlPrivacy.checked = cfg.privacy_blur;
    ctrlEnhancer.value = cfg.enhancer_mode;
    ctrlDarken.value = cfg.demo_darken_factor;
    document.getElementById("darken-val").textContent = Number(cfg.demo_darken_factor).toFixed(2);
    ctrlCooldown.value = cfg.min_display_sec;
    ctrlSourceUrl.value = String(cfg.source);
    updatePrivacyPill(cfg.privacy_blur);
  } catch (err) {
    console.error(err);
  }
}

function connectWS() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/telemetry`);
  const dot = document.getElementById("ws-dot");

  ws.onopen = () => dot.classList.add("connected");
  ws.onclose = () => {
    dot.classList.remove("connected");
    setTimeout(connectWS, 1500);
  };
  ws.onmessage = (ev) => {
    try {
      updateTelemetry(JSON.parse(ev.data));
    } catch (err) {
      console.error(err);
    }
  };
}

let lastFramelineData = [];

function drawFrameline(timesMs) {
  lastFramelineData = Array.isArray(timesMs) ? timesMs : [];
  const canvas = document.getElementById("frameline-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const cssW = Math.max(180, canvas.clientWidth || 420);
  const cssH = 76;
  if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  const minEl = document.getElementById("frameline-min");
  const maxEl = document.getElementById("frameline-max");
  if (!lastFramelineData.length) {
    if (minEl) minEl.textContent = "min -- ms";
    if (maxEl) maxEl.textContent = "max -- ms";
    return;
  }

  const minMs = Math.min(...lastFramelineData);
  const maxMs = Math.max(...lastFramelineData);
  const avgMs = lastFramelineData.reduce((a, b) => a + b, 0) / lastFramelineData.length;
  if (minEl) minEl.textContent = `min ${minMs.toFixed(1)} ms`;
  if (maxEl) maxEl.textContent = `max ${maxMs.toFixed(1)} ms`;

  const padY = 6;
  const yCeiling = Math.max(40, maxMs * 1.15);
  const yFor = (ms) => cssH - padY - (Math.min(ms, yCeiling) / yCeiling) * (cssH - padY * 2);

  // Reference target lines: 33.3 ms (30 FPS) & 66.7 ms (15 FPS)
  ctx.save();
  ctx.setLineDash([3, 3]);
  ctx.lineWidth = 1;
  ctx.font = "10px Segoe UI, sans-serif";
  for (const [refMs, label] of [[33.3, "30fps"], [66.7, "15fps"]]) {
    if (refMs <= yCeiling * 0.92) {
      const ry = yFor(refMs);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
      ctx.beginPath();
      ctx.moveTo(0, ry);
      ctx.lineTo(cssW, ry);
      ctx.stroke();
      ctx.fillStyle = "rgba(148, 163, 184, 0.65)";
      ctx.fillText(label, 4, Math.max(10, ry - 2));
    }
  }
  ctx.restore();

  const n = lastFramelineData.length;
  const stepX = n > 1 ? cssW / (n - 1) : cssW;

  // Gradient fill under the frametime curve
  const grad = ctx.createLinearGradient(0, 0, 0, cssH);
  grad.addColorStop(0, "rgba(56, 189, 248, 0.28)");
  grad.addColorStop(1, "rgba(56, 189, 248, 0.02)");

  ctx.beginPath();
  lastFramelineData.forEach((ms, idx) => {
    const x = idx * stepX;
    const y = yFor(ms);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 1.75;
  ctx.stroke();

  ctx.lineTo((n - 1) * stepX, cssH);
  ctx.lineTo(0, cssH);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();

  // Highlight frame-time stutter spikes (> 1.5x rolling mean)
  ctx.fillStyle = "#f59e0b";
  lastFramelineData.forEach((ms, idx) => {
    if (ms > avgMs * 1.5) {
      ctx.beginPath();
      ctx.arc(idx * stepX, yFor(ms), 2.3, 0, Math.PI * 2);
      ctx.fill();
    }
  });
}

window.addEventListener("resize", () => drawFrameline(lastFramelineData));

async function fetchInitialStats() {
  try {
    const res = await fetch("/api/stats");
    if (!res.ok) return;
    const data = await res.json();
    if (data && data.live) {
      updateTelemetry(data.live);
    }
  } catch (err) {
    console.error(err);
  }
}

initConfig();
fetchInitialStats();
connectWS();
window.addEventListener("load", attachMjpegStream);
