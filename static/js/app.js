const dropArea = document.getElementById("drop-area");
const fileInput = document.getElementById("fileInput");
const loader = document.getElementById("loader");
const results = document.getElementById("results");

let waveformChartInstance = null;

// 1. Enable click-to-select file dialog
dropArea.addEventListener("click", () => {
  fileInput.click();
});

// 2. Prevent browser default behavior and highlight box on drag
["dragenter", "dragover"].forEach(name => {
  dropArea.addEventListener(name, (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropArea.classList.add("border-teal-400");
  });
});

["dragleave", "drop"].forEach(name => {
  dropArea.addEventListener(name, (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropArea.classList.remove("border-teal-400");
  });
});

// 3. Handle dropped files
dropArea.addEventListener("drop", (e) => {
  if (e.dataTransfer.files && e.dataTransfer.files.length) {
    fileInput.files = e.dataTransfer.files;
    handleUpload();
  }
});

// 4. Handle file selection via file picker
fileInput.addEventListener("change", () => handleUpload());

async function handleUpload() {
  if (!fileInput.files.length) return;
  const file = fileInput.files[0];

  document.getElementById("file-info").innerText = `Uploaded: ${file.name}`;
  document.getElementById("file-info").classList.remove("hidden");

  // Load selected audio into the player
  const audioPlayer = document.getElementById("audioPlayback");
  if (audioPlayer) {
    audioPlayer.src = URL.createObjectURL(file);
    audioPlayer.load();
  }

  const formData = new FormData();
  formData.append("audio", file);

  loader.classList.remove("hidden");
  results.classList.add("hidden");

  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      body: formData
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Analysis error");

    renderUI(data);
  } catch (err) {
    alert(`Detection Failed: ${err.message}`);
  } finally {
    loader.classList.add("hidden");
  }
}

function renderUI(data) {
  results.classList.remove("hidden");

  // Verdict Banner
  const banner = document.getElementById("verdict-banner");
  const verdictLabel = document.getElementById("verdict-label");
  const isFake = data.ensemble_verdict.label === "FAKE";

  banner.className = `p-6 rounded-xl border flex flex-col md:flex-row items-center justify-between gap-4 ${
    isFake ? "verdict-fake" : "verdict-real"
  }`;
  verdictLabel.innerText = data.ensemble_verdict.label;
  document.getElementById("verdict-summary").innerText = data.ensemble_verdict.summary;
  document.getElementById("verdict-confidence").innerText = `${data.ensemble_verdict.confidence.toFixed(1)}%`;

  // Metadata
  const metaUl = document.getElementById("metadata-list");
  metaUl.innerHTML = Object.entries(data.metadata)
    .map(([k, v]) => `<li><span class="text-slate-400 capitalize">${k.replace("_", " ")}:</span> ${v}</li>`)
    .join("");

  // Model Bars
  const modelBars = document.getElementById("model-bars");
  modelBars.innerHTML = Object.entries(data.model_breakdown)
    .map(([mName, info]) => `
      <div>
        <div class="flex justify-between text-xs mb-1">
          <span class="uppercase tracking-wide text-slate-300 font-semibold">${mName}</span>
          <span class="${info.label === 'FAKE' ? 'text-red-400' : 'text-emerald-400'} font-bold">
            ${info.label} (${info.fake_prob.toFixed(1)}% Fake Prob)
          </span>
        </div>
        <div class="w-full bg-slate-700 h-2 rounded-full overflow-hidden">
          <div class="h-2 ${info.fake_prob > 50 ? 'bg-red-500' : 'bg-emerald-500'}" style="width: ${info.fake_prob}%"></div>
        </div>
      </div>
    `).join("");

  // Features Table
  const featsDiv = document.getElementById("features-table");
  featsDiv.innerHTML = Object.entries(data.features_extracted)
    .map(([k, v]) => `
      <div class="bg-slate-900 p-3 rounded-lg border border-slate-700">
        <span class="text-slate-400 text-xs block mb-1 font-medium">${k}</span>
        <span class="font-mono text-sm text-teal-300 font-semibold">${v}</span>
      </div>
    `).join("");

  // Waveform Chart
  renderWaveformChart(data.visualizations.waveform);
}

function renderWaveformChart(points) {
  const ctx = document.getElementById("waveformChart").getContext("2d");
  if (waveformChartInstance) waveformChartInstance.destroy();

  waveformChartInstance = new Chart(ctx, {
    type: "line",
    data: {
      labels: points.map((_, i) => i),
      datasets: [{
        data: points,
        borderColor: "#2dd4bf",
        borderWidth: 1.5,
        pointRadius: 0,
        fill: false,
        tension: 0.1
      }]
    },
    options: {
      responsive: true,
      plugins: { legend: { display: false } },
      scales: {
        x: { display: false },
        y: { grid: { color: "#334155" }, ticks: { color: "#94a3b8" } }
      }
    }
  });
}