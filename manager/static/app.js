const $ = (selector) => document.querySelector(selector);

let currentJob = null;
let currentStream = null;
let lastState = null;
let metrics = null;
let busy = false;

const LIMIT_KEYS = [
  "max_active_jobs",
  "max_training_jobs",
  "max_te_jobs",
  "max_vae_jobs",
  "max_denoise_jobs",
];

const THERMAL_KEYS = ["max_temp", "temp_poll"];

function bytes(value) {
  if (value === null || value === undefined || value === 0) return "--";
  const gib = value / 1024 ** 3;
  if (gib >= 1) return `${gib.toFixed(2)} GiB`;
  return `${(value / 1024 ** 2).toFixed(0)} MiB`;
}

function span(className, text) {
  const element = document.createElement("span");
  element.className = className;
  element.textContent = text;
  return element;
}

function has(value) {
  return typeof value === "number" && Number.isFinite(value);
}

async function getJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return response.json();
}

async function postJSON(url, body) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `${url}: ${response.status}`);
  return data;
}

function specFromForm(form) {
  const spec = {};
  for (const [key, value] of new FormData(form).entries()) {
    if (value === "") continue;
    if (key === "stream_denoiser") {
      spec[key] = true;
      continue;
    }
    spec[key] = ["width", "height", "steps", "seed", "rank", "alpha", "target_res"].includes(key)
      ? Number(value)
      : ["lr"].includes(key)
        ? Number(value)
        : value;
  }
  return spec;
}

function cells(element, ratio) {
  if (!element) return;
  const count = Number(element.dataset.count || 16);
  if (element.children.length !== count) {
    element.textContent = "";
    for (let index = 0; index < count; index += 1) {
      element.appendChild(document.createElement("i"));
    }
  }
  const safe = Number.isFinite(ratio) ? Math.max(0, Math.min(1, ratio)) : 0;
  const lit = Math.round(safe * count);
  for (let index = 0; index < count; index += 1) {
    element.children[index].className = index < lit ? "on" : "";
  }
}

function setPlain(id, text) {
  const element = document.getElementById(id);
  if (element && element.textContent !== text) element.textContent = text;
}

function setLink(ok) {
  const element = $("#link");
  if (!element) return;
  element.classList.toggle("off", !ok);
  element.querySelector("b").textContent = ok ? "LIVE" : "NO LINK";
}

function tickClock() {
  setPlain("clock", new Date().toLocaleTimeString("en-GB", { hour12: false }));
}

function renderGpu() {
  const state = lastState || {};
  const active = state.active_jobs || [];
  document.body.classList.toggle("is-live", active.length > 0);

  const sample = metrics || {};

  if (has(sample.temperature_c)) setPlain("gpu-temp", String(sample.temperature_c));
  else setPlain("gpu-temp", "--");

  const temp = document.getElementById("gpu-temp");
  if (temp) {
    const limit = state.max_temp;
    temp.classList.toggle(
      "hot",
      has(sample.temperature_c) && has(limit) && limit > 0 && sample.temperature_c >= limit,
    );
  }

  if (has(sample.utilization)) {
    setPlain("gpu-util", `${sample.utilization}%`);
    cells($("#gpu-util-bar"), sample.utilization / 100);
  } else {
    setPlain("gpu-util", "--%");
    cells($("#gpu-util-bar"), 0);
  }

  if (has(sample.memory_used_mb) && has(sample.memory_total_mb) && sample.memory_total_mb > 0) {
    const used = (sample.memory_used_mb / 1024).toFixed(2);
    const total = (sample.memory_total_mb / 1024).toFixed(2);
    setPlain("gpu-vram", `${used} / ${total} GiB`);
    cells($("#gpu-vram-bar"), sample.memory_used_mb / sample.memory_total_mb);
  } else {
    setPlain("gpu-vram", "--");
    cells($("#gpu-vram-bar"), 0);
  }

  setPlain("gpu-power", has(sample.power_w) ? `${sample.power_w.toFixed(0)} W` : "--");
  setPlain("gpu-free", has(state.free_bytes) ? bytes(state.free_bytes) : "--");
  setPlain("gpu-peak", has(state.peak_bytes) ? bytes(state.peak_bytes) : "--");
  setPlain(
    "gpu-loaded",
    (state.models || [])
      .map((item) => (item.device === "stream" ? `${item.key} (stream)` : item.key))
      .join(" ") || "none",
  );
}

function connectMetrics() {
  if (typeof EventSource === "undefined") return;
  const source = new EventSource("/api/metrics");
  source.onmessage = (event) => {
    try {
      metrics = JSON.parse(event.data);
    } catch (error) {
      return;
    }
    renderGpu();
  };
  source.onerror = () => {
    metrics = null;
    renderGpu();
  };
}

function renderCache(keys) {
  const box = $("#cache-chips");
  if (box) {
    box.textContent = "";
    if (!keys.length) {
      const chip = span("ticket ticket--empty", "none");
      box.appendChild(chip);
    } else {
      for (const key of keys) box.appendChild(span("ticket", key));
    }
  }
  const input = $("#cache");
  if (input && document.activeElement !== input) input.value = keys.join(", ");
}

function renderActive(jobs) {
  const list = $("#active-list");
  if (!list) return;
  setPlain("active-count", String(jobs.length));
  list.textContent = "";
  if (!jobs.length) {
    const item = document.createElement("li");
    item.className = "empty";
    item.textContent = "待機 // no stage running";
    list.appendChild(item);
    return;
  }
  for (const job of jobs) {
    const progress = job.progress || [0, 0];
    const total = progress[1] || 0;
    const bar = document.createElement("div");
    bar.className = "cells run-bar";
    bar.dataset.count = "40";
    cells(bar, total > 0 ? progress[0] / total : 0);

    const item = document.createElement("li");
    item.dataset.job = job.id;
    item.append(
      span("run-kind", job.kind),
      span("run-id", job.id.slice(0, 8)),
      span("run-models", (job.models || []).join(" ") || "-"),
      bar,
      span("run-progress", total > 0 ? `${progress[0]}/${total}` : "--"),
    );
    item.addEventListener("click", () => openLog(job.parent || job.id));
    list.appendChild(item);
  }
}

function renderJobs(jobs) {
  const body = $("#job-rows");
  if (!body) return;
  body.textContent = "";
  const counts = { queued: 0, waiting: 0, running: 0, done: 0, failed: 0, cancelled: 0 };
  for (const job of jobs) {
    if (counts[job.state] !== undefined) counts[job.state] += 1;
    const progress = job.stage_progress || job.progress || [0, 0];

    const row = document.createElement("tr");
    if (job.id === currentJob) row.className = "selected";

    const state = document.createElement("td");
    state.appendChild(span(`tag tag--${job.state}`, job.state));

    const error = document.createElement("td");
    if (job.error) {
      error.className = "cell-error";
      error.textContent = job.error;
    }

    for (const cell of [
      document.createElement("td"),
      document.createElement("td"),
      state,
      document.createElement("td"),
      document.createElement("td"),
      document.createElement("td"),
    ]) {
      row.appendChild(cell);
    }
    row.children[0].textContent = job.index;
    row.children[1].textContent = job.kind;
    row.children[3].textContent =
      job.stage === job.state
        ? job.stage
        : `${job.stage || ""} ${job.stage_state || ""}`.trim();
    row.children[4].textContent = progress[1] ? `${progress[0]}/${progress[1]}` : "--";
    row.children[5].textContent = bytes(job.peak);
    row.appendChild(error);

    const action = document.createElement("td");
    if (["queued", "waiting"].includes(job.state)) {
      const cancel = document.createElement("button");
      cancel.type = "button";
      cancel.className = "cancel";
      cancel.textContent = "cancel";
      cancel.addEventListener("click", async (event) => {
        event.stopPropagation();
        try {
          await postJSON(`/api/jobs/${job.id}/cancel`, {});
        } catch (error) {
          console.warn(error);
        }
        refresh();
      });
      action.appendChild(cancel);
    }
    row.appendChild(action);

    row.addEventListener("click", () => openLog(job.id));
    body.appendChild(row);
  }
  const queued = counts.queued + counts.waiting;
  setPlain(
    "queue-counts",
    `${queued} queued · ${counts.running} running · ${counts.done} done`,
  );
}

function renderRequests(requests) {
  const list = $("#requests");
  if (!list) return;
  list.textContent = "";
  if (!requests.length) {
    const item = document.createElement("li");
    item.className = "empty";
    item.textContent = "idle";
    list.appendChild(item);
    return;
  }
  for (const request of requests) {
    const total = request.total_bytes || 0;
    const bar = document.createElement("div");
    bar.className = "cells";
    bar.dataset.count = "24";
    cells(bar, total > 0 ? request.done_bytes / total : 0);

    const item = document.createElement("li");
    item.append(
      span("path", request.relative),
      span(
        "bytes",
        `${bytes(request.done_bytes)} / ${total ? bytes(total) : "?"}`,
      ),
      bar,
    );
    list.appendChild(item);
  }
}

function renderArtifacts(artifacts) {
  const list = $("#artifact-list");
  if (!list) return;
  list.textContent = "";
  let shown = 0;
  for (const artifact of artifacts) {
    if (!artifact.exists) continue;
    list.appendChild(span("artifact", artifact.path));
    shown += 1;
  }
  if (!shown) list.appendChild(span("empty", "none yet"));
}

function openLog(jobId) {
  currentJob = jobId;
  setPlain("log-id", jobId ? jobId.slice(0, 8) : "--");
  const pane = $("#log-text");
  if (pane) pane.textContent = "";
  if (currentStream) currentStream.close();
  currentStream = new EventSource(`/api/jobs/${jobId}/log`);
  currentStream.onmessage = (event) => {
    const line = JSON.parse(event.data);
    pane.textContent += `${line}\n`;
    pane.scrollTop = pane.scrollHeight;
  };
}

const genForm = $("#gen-form");
if (genForm) {
  genForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const spec = specFromForm(genForm);
    const image = spec.image;
    const lora = spec.lora;
    delete spec.image;
    delete spec.lora;
    if (image) spec.images = [image];
    if (lora) spec.loras = lora.split(",").map((item) => item.trim()).filter(Boolean);
    try {
      await postJSON("/api/jobs", { kind: "gen", spec });
      $("#gen-error").textContent = "";
    } catch (error) {
      $("#gen-error").textContent = error.message;
    }
  });
}

const trainForm = $("#train-form");
if (trainForm) {
  trainForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    try {
      await postJSON("/api/jobs", { kind: "train", spec: specFromForm(trainForm) });
      $("#train-error").textContent = "";
    } catch (error) {
      $("#train-error").textContent = error.message;
    }
  });
}

for (const name of LIMIT_KEYS) {
  const box = $(`#limit-${name}`);
  if (!box) continue;
  box.addEventListener("change", async () => {
    const value = Number(box.value);
    if (!Number.isInteger(value) || value < 0) {
      $("#limits-error").textContent = `${name} must be 0 or more`;
      return;
    }
    try {
      await postJSON("/api/config", { [name]: value });
      $("#limits-error").textContent = "";
    } catch (error) {
      $("#limits-error").textContent = error.message;
    }
    refresh();
  });
}

for (const name of THERMAL_KEYS) {
  const box = $(`#thermal-${name}`);
  if (!box) continue;
  box.addEventListener("change", async () => {
    const raw = box.value.trim();
    let value;
    if (name === "max_temp") {
      value = raw === "" ? null : Number(raw);
      if (value !== null && (!Number.isInteger(value) || value < 0)) {
        $("#thermal-error").textContent = "max temp must be 0 or more";
        return;
      }
    } else {
      value = Number(raw);
      if (!Number.isFinite(value) || value <= 0) {
        $("#thermal-error").textContent = "poll must be more than 0";
        return;
      }
    }
    try {
      await postJSON("/api/config", { [name]: value });
      $("#thermal-error").textContent = "";
    } catch (error) {
      $("#thermal-error").textContent = error.message;
    }
    refresh();
  });
}

const cacheBox = $("#cache");
if (cacheBox) {
  cacheBox.addEventListener("change", async () => {
    try {
      await postJSON("/api/config", { cache: cacheBox.value });
      $("#limits-error").textContent = "";
    } catch (error) {
      $("#limits-error").textContent = error.message;
    }
    refresh();
  });
}

const manifestForm = $("#manifest-form");
if (manifestForm) {
  manifestForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const form = new FormData();
    form.append("file", manifestForm.file.files[0]);
    form.append("defaults", manifestForm.defaults.value || "{}");
    const response = await fetch("/api/batches", { method: "POST", body: form });
    const data = await response.json().catch(() => ({}));
    $("#manifest-result").textContent = response.ok
      ? `${data.jobs.length} jobs queued, ${(data.errors || []).length} rows rejected`
      : data.error;
    refresh();
  });
}

async function refresh() {
  if (busy) return;
  busy = true;
  try {
    const state = await getJSON("/api/state");
    lastState = state;
    setPlain("roots", state.server_root || "(no root)");
    setPlain("port", `PORT ${state.port}`);
    for (const name of LIMIT_KEYS) {
      const box = $(`#limit-${name}`);
      if (box && document.activeElement !== box) box.value = state[name];
    }
    for (const name of THERMAL_KEYS) {
      const box = $(`#thermal-${name}`);
      if (box && document.activeElement !== box) box.value = state[name] ?? "";
    }
    renderGpu();
    renderCache(state.cache || []);
    renderActive(state.active_jobs || []);

    const [jobs, requests, artifacts] = await Promise.all([
      getJSON("/api/jobs"),
      getJSON("/api/artifacts/requests"),
      getJSON("/api/artifacts"),
    ]);
    renderJobs(jobs);
    renderRequests(requests);
    renderArtifacts(artifacts);
    setLink(true);
  } catch (error) {
    setLink(false);
  } finally {
    busy = false;
  }
}

if ($("#dashboard")) {
  connectMetrics();
  tickClock();
  refresh();
  setInterval(refresh, 1000);
  setInterval(tickClock, 1000);
}
