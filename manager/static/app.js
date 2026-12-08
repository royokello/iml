const $ = (selector) => document.querySelector(selector);

let currentJob = null;
let currentStream = null;

function bytes(value) {
  if (value === null || value === undefined) return "-";
  const gib = value / 1024 ** 3;
  if (gib >= 1) return `${gib.toFixed(2)} GiB`;
  return `${(value / 1024 ** 2).toFixed(0)} MiB`;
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
    spec[key] = ["width", "height", "steps", "seed", "rank", "alpha", "target_res"].includes(key)
      ? Number(value)
      : ["lr"].includes(key)
        ? Number(value)
        : value;
  }
  return spec;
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
    } catch (error) {
      alert(error.message);
    }
  });
}

const trainForm = $("#train-form");
if (trainForm) {
  trainForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    try {
      await postJSON("/api/jobs", { kind: "train", spec: specFromForm(trainForm) });
    } catch (error) {
      alert(error.message);
    }
  });
}

const LIMIT_KEYS = [
  "max_active_jobs",
  "max_training_jobs",
  "max_te_jobs",
  "max_vae_jobs",
  "max_denoise_jobs",
];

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

const THERMAL_KEYS = ["max_temp", "temp_poll"];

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
  });
}

function renderJobs(jobs) {
  const body = $("#job-rows");
  body.textContent = "";
  for (const job of jobs.slice().reverse()) {
    const row = document.createElement("tr");
    if (job.id === currentJob) row.className = "selected";
    const cells = [
      job.index,
      job.kind,
      job.state,
      job.stage
        ? `${job.stage} ${job.stage_id || ""} ${job.stage_state || ""}`.trim()
        : "",
      `${(job.stage_progress || job.progress)[0]}/${(job.stage_progress || job.progress)[1]}`,
      bytes(job.peak),
      job.error || "",
    ];
    for (const value of cells) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.appendChild(cell);
    }
    const action = document.createElement("td");
    if (["queued", "waiting"].includes(job.state)) {
      const cancel = document.createElement("button");
      cancel.textContent = "cancel";
      cancel.addEventListener("click", () => postJSON(`/api/jobs/${job.id}/cancel`, {}));
      action.appendChild(cancel);
    }
    row.appendChild(action);
    row.addEventListener("click", () => openLog(job.id));
    body.appendChild(row);
  }
}

function openLog(jobId) {
  currentJob = jobId;
  $("#log-text").textContent = "";
  if (currentStream) currentStream.close();
  currentStream = new EventSource(`/api/jobs/${jobId}/log`);
  currentStream.onmessage = (event) => {
    const line = JSON.parse(event.data);
    const pane = $("#log-text");
    pane.textContent += `${line}\n`;
    pane.scrollTop = pane.scrollHeight;
  };
}

function renderActive(jobs) {
  const list = $("#active-list");
  list.textContent = "";
  if (!jobs.length) {
    const item = document.createElement("li");
    item.textContent = "none";
    list.appendChild(item);
    return;
  }
  for (const job of jobs) {
    const item = document.createElement("li");
    item.textContent = `${job.kind} ${job.id}  ${job.progress[0]}/${job.progress[1]}  ${job.models.join(", ")}`;
    if (job.parent) {
      item.style.cursor = "pointer";
      item.addEventListener("click", () => openLog(job.parent));
    }
    list.appendChild(item);
  }
}

function renderRequests(requests) {
  const list = $("#requests");
  list.textContent = "";
  for (const request of requests) {
    const item = document.createElement("li");
    item.textContent = `${request.relative} — ${bytes(request.done_bytes)} / ${request.total_bytes ? bytes(request.total_bytes) : "?"}`;
    list.appendChild(item);
  }
}

function renderArtifacts(artifacts) {
  const list = $("#artifact-list");
  list.textContent = "";
  for (const artifact of artifacts) {
    if (!artifact.exists) continue;
    const item = document.createElement("span");
    item.textContent = artifact.path;
    list.appendChild(item);
  }
}

async function refresh() {
  try {
    const state = await getJSON("/api/state");
    $("#roots").textContent = state.server_root;
    const loaded =
      (state.models || [])
        .map((item) => `${item.key} (${item.device})`)
        .join(", ") || "none";
    $("#gpu-text").textContent = `free ${bytes(state.free_bytes)} · peak ${bytes(state.peak_bytes)} · loaded ${loaded}`;
    for (const name of LIMIT_KEYS) {
      const box = $(`#limit-${name}`);
      if (box && document.activeElement !== box) box.value = state[name];
    }
    for (const name of THERMAL_KEYS) {
      const box = $(`#thermal-${name}`);
      if (box && document.activeElement !== box) box.value = state[name] ?? "";
    }
    if (cacheBox && document.activeElement !== cacheBox) {
      cacheBox.value = (state.cache || []).join(", ");
    }
    renderActive(state.active_jobs || []);
    renderJobs(await getJSON("/api/jobs"));
    renderRequests(await getJSON("/api/artifacts/requests"));
    renderArtifacts(await getJSON("/api/artifacts"));
  } catch (error) {
    $("#gpu-text").textContent = error.message;
  }
}

if ($("#dashboard")) {
  refresh();
  setInterval(refresh, 1000);
}
