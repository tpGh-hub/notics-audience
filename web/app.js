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
  pill.textContent = enabled ? "Zero-Storage · Blur ON" : "Zero-Storage · Blur OFF";
}

const ctrlPrivacy = document.getElementById("ctrl-privacy");
const ctrlEnhancer = document.getElementById("ctrl-enhancer");
const ctrlDarken = document.getElementById("ctrl-darken");
const ctrlCooldown = document.getElementById("ctrl-cooldown");
const ctrlUpload = document.getElementById("ctrl-upload");
const ctrlSourceUrl = document.getElementById("ctrl-source-url");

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

function renderBars(containerId, counts, keys) {
  const el = document.getElementById(containerId);
  const total = Math.max(1, Object.values(counts).reduce((a, b) => a + b, 0));
  el.innerHTML = keys
    .map((k) => {
      const val = counts[k] || 0;
      const pct = Math.round((val / total) * 100);
      return `
        <div class="bar-row">
          <div class="bar-head"><span>${k}</span><span>${val} (${pct}%)</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
        </div>`;
    })
    .join("");
}

function updateTelemetry(t) {
  document.getElementById("pipeline-status").textContent = `status: ${t.status} · ${t.fps} FPS`;
  document.getElementById("kpi-active").textContent = t.active_count;
  document.getElementById("kpi-unique").textContent = t.unique_visitors_total;
  document.getElementById("kpi-dwell").textContent = `${t.avg_dwell_sec.toFixed(1)}s`;
  document.getElementById("kpi-attention").textContent = `${Math.round(t.attention_rate * 100)}%`;
  document.getElementById("enhancer-used").textContent = `enhancer: ${t.enhancer_mode_used}`;

  const lightPill = document.getElementById("light-pill");
  lightPill.textContent = `Lum: ${t.luminance.toFixed(0)} ${t.is_low_light ? "(LOW LIGHT)" : "(NORMAL)"}`;
  lightPill.classList.toggle("dark", t.is_low_light);

  renderBars("age-bars", t.age_bucket_counts || {}, ["child", "teen", "young_adult", "adult", "senior"]);
  renderBars("gender-bars", t.gender_counts || {}, ["female", "male"]);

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

initConfig();
connectWS();
window.addEventListener("load", attachMjpegStream);
