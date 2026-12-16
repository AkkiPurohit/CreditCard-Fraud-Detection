// ---- Config ----
const API_HOST = window.location.hostname || "127.0.0.1";
const API_BASE = `http://${API_HOST}:8000/api`;

// ---- Token helpers ----
function saveToken(t) { localStorage.setItem("jwt", t); }
function getToken() { return localStorage.getItem("jwt"); }
function clearToken() { localStorage.removeItem("jwt"); }
function authHeaders() {
  const t = getToken();
  return t ? { "Authorization": `Bearer ${t}` } : {};
}

// ---- Utils ----
function $(id) { return document.getElementById(id); }
function qs(p) { return new URLSearchParams(window.location.search).get(p); }

async function safeFetch(url, options = {}) {
  try {
    const res = await fetch(url, options);
    return res;
  } catch (_) {
    throw mkErr(
      0,
      `Failed to reach the API. Make sure the backend is running at http://${API_HOST}:8000 ` +
      `and you opened the site via http://${API_HOST}:5500 (same host).`
    );
  }
}

function mkErr(code, msg) {
  const e = new Error(msg);
  e.code = code;
  return e;
}

// ---- Auth API ----
async function apiLogin(email, password) {
  const url = `${API_BASE}/login`;             // single, known-good route
  const res = await safeFetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password })
  });
  if (!res.ok) {
    let msg = `Login failed (${res.status})`;
    try {
      const e = await res.json();
      if (e && e.error) msg = e.error;
    } catch {}
    throw mkErr(res.status, msg);
  }
  return res.json();
}

async function apiRegister(email, password) {
  const url = `${API_BASE}/register`;          // single, known-good route
  const res = await safeFetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password })
  });
  if (!res.ok) {
    let msg = `Register failed (${res.status})`;
    try {
      const e = await res.json();
      if (e && e.error) msg = e.error;
    } catch {}
    throw mkErr(res.status, msg);
  }
  return res.json();
}

// ---- Index (login) ----
// Behavior: Try login. If the server says 404 "User not found", auto-register, then log in.
// UI remains identical (single Login button).
function initIndex() {
  const form = $("loginForm");
  if (!form) return;
  const emailEl = $("email");
  const passEl = $("password");

  let errEl = $("loginError");
  if (!errEl) {
    errEl = document.createElement("p");
    errEl.id = "loginError";
    errEl.className = "muted";
    errEl.style.color = "#ff6b6b";
    form.appendChild(errEl);
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    errEl.textContent = "";
    const email = emailEl.value.trim();
    const password = passEl.value;

    if (!email || !password) {
      errEl.textContent = "Email and password are required.";
      return;
    }

    try {
      // 1) Try normal login
      const data = await apiLogin(email, password);
      if (!data.token) throw mkErr(0, "Missing token in response");
      saveToken(data.token);
      window.location.href = "dashboard.html";
    } catch (err) {
      // 2) If user not found, auto-register then sign in
      if (err && (err.code === 404 || /not found/i.test(String(err.message)))) {
        try {
          const reg = await apiRegister(email, password);
          if (!reg.token) throw mkErr(0, "Missing token after register");
          saveToken(reg.token);                 // already signed in after register
          window.location.href = "dashboard.html";
        } catch (regErr) {
          errEl.textContent = regErr.message || "Registration failed.";
        }
      } else {
        errEl.textContent = err.message || "Login failed.";
      }
    }
  });
}

// ---- Upload ----
function initUpload() {
  const form = $("uploadForm");
  const statusEl = $("status");
  if (!form) return;

  if (!getToken()) { window.location.href = "index.html"; return; }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInput = $("fileInput");
    if (!fileInput.files.length) {
      statusEl.textContent = "Please choose a CSV first.";
      return;
    }
    const formData = new FormData();
    formData.append("file", fileInput.files[0]);

    statusEl.textContent = "Uploading & analyzing…";
    try {
      const resp = await safeFetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: authHeaders(),
        body: formData
      });
      if (!resp.ok) {
        let msg = `HTTP ${resp.status}`;
        try { const e = await resp.json(); if (e && e.error) msg = e.error; } catch {}
        throw mkErr(resp.status, msg);
      }
      const data = await resp.json();
      const result = encodeURIComponent(data.result);
      const confidencePct = encodeURIComponent((data.confidence * 100).toFixed(1) + "%");
      const uploadId = encodeURIComponent(data.upload_id || "");
      window.location.href = `result.html?result=${result}&confidence=${confidencePct}&upload_id=${uploadId}`;
    } catch (err) {
      statusEl.textContent = "Error: " + (err.message || "Failed to upload.");
    }
  });
}

// ---- Result ----
function initResult() {
  const resultEl = $("displayResult");
  const confEl = $("displayConfidence");
  const uploadEl = $("displayUploadId");
  if (!resultEl) return;
  resultEl.textContent = qs("result") || "—";
  confEl.textContent = qs("confidence") || "—";
  uploadEl.textContent = qs("upload_id") || "—";
}

// ---- Dashboard ----
let lineChart, pieChart, barChart;
let DASH_INTERVAL = null;
let isRefreshing = false;

async function fetchMetrics() {
  const res = await safeFetch(`${API_BASE}/metrics`, {
    headers: authHeaders(),
    cache: "no-store"
  });
  if (!res.ok) throw mkErr(res.status, `Failed to load metrics (HTTP ${res.status})`);
  return res.json();
}

function setKpis(data) {
  const { total_transactions, fraud_cases, genuine_cases } = data;
  const set = (id, val) => { const el = $(id); if (el) el.textContent = Number(val || 0).toLocaleString(); };
  set("totalTransactions", total_transactions);
  set("fraudCases", fraud_cases);
  set("genuineCases", genuine_cases);
}

function destroyCharts() { [lineChart, pieChart, barChart].forEach(c => c && c.destroy && c.destroy()); lineChart = pieChart = barChart = null; }

function resetCanvas(id) {
  const cv = document.getElementById(id);
  if (!cv) return null;
  const parent = cv.parentElement;
  const w = (parent && parent.clientWidth) ? parent.clientWidth : (cv.clientWidth || 600);
  const h = (parent && parent.clientHeight) ? parent.clientHeight : (cv.clientHeight || 280);
  cv.width = w; cv.height = h;
  const ctx = cv.getContext("2d"); if (ctx) ctx.clearRect(0, 0, cv.width, cv.height);
  return ctx;
}

function renderCharts(data) {
  const ts = data.timeseries || [];
  const labels = ts.map(d => d.day);
  const fraudSeries = ts.map(d => d.fraud);
  const genuineSeries = ts.map(d => d.genuine);
  const totals = ts.map(d => d.total);

  destroyCharts();

  const pieCtx = resetCanvas("fraudPieChart");
  if (pieCtx) {
    pieChart = new Chart(pieCtx, {
      type: "pie",
      data: { labels: ["Fraud", "Genuine"], datasets: [{ data: [data.fraud_cases, data.genuine_cases] }] },
      options: { responsive: true, maintainAspectRatio: false }
    });
  }

  const lineCtx = resetCanvas("fraudLineChart");
  if (lineCtx) {
    lineChart = new Chart(lineCtx, {
      type: "line",
      data: {
        labels,
        datasets: [
          { label: "Fraud", data: fraudSeries },
          { label: "Genuine", data: genuineSeries }
        ]
      },
      options: { responsive: true, maintainAspectRatio: false }
    });
  }

  const barCtx = resetCanvas("fraudBarChart");
  if (barCtx) {
    barChart = new Chart(barCtx, {
      type: "bar",
      data: { labels, datasets: [{ label: "Total Transactions", data: totals }] },
      options: { responsive: true, maintainAspectRatio: false }
    });
  }
}

async function refreshDashboard() {
  if (isRefreshing) return;
  isRefreshing = true;
  const errEl = $("dashError");
  try {
    const metrics = await fetchMetrics();
    setKpis(metrics);
    renderCharts(metrics);
    if (errEl) errEl.textContent = "";
  } catch (e) {
    console.error("Dashboard Error:", e);
    if (String(e.message).includes("401")) {
      clearToken();
      if (errEl) errEl.textContent = "Session expired. Please log in.";
      setTimeout(() => (window.location.href = "index.html"), 800);
    } else {
      if (errEl) errEl.textContent = `Failed to load metrics. Backend at http://${API_HOST}:8000 running?`;
    }
  } finally { isRefreshing = false; }
}

function initDashboard() {
  if (!getToken()) { window.location.href = "index.html"; return; }
  if (DASH_INTERVAL) clearInterval(DASH_INTERVAL);
  refreshDashboard();
  DASH_INTERVAL = setInterval(() => { if (!isRefreshing) refreshDashboard(); }, 60000);
}

// ---- Router ----
document.addEventListener("DOMContentLoaded", () => {
  const page = document.body.getAttribute("data-page");
  if (page === "index") initIndex();
  if (page === "upload") initUpload();
  if (page === "result") initResult();
  if (page === "dashboard") initDashboard();
});
