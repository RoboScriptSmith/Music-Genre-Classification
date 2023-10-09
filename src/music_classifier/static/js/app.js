document.addEventListener("DOMContentLoaded", () => {
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("audioFile");
  const browseBtn = document.getElementById("browseBtn");
  const classifyBtn = document.getElementById("classifyBtn");
  const fileLabel = document.getElementById("fileLabel");
  const sampleSelect = document.getElementById("sampleSelect");
  const sampleBtn = document.getElementById("sampleBtn");
  const resultCard = document.getElementById("resultCard");
  const predictedGenre = document.getElementById("predictedGenre");
  const confidenceScore = document.getElementById("confidenceScore");
  const barsContainer = document.getElementById("barsContainer");
  const errorBanner = document.getElementById("errorBanner");

  let selectedFile = null;

  browseBtn.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length) {
      selectedFile = fileInput.files[0];
      fileLabel.textContent = `Selected: ${selectedFile.name}`;
    }
  });

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    if (e.dataTransfer.files.length) {
      selectedFile = e.dataTransfer.files[0];
      fileLabel.textContent = `Selected: ${selectedFile.name}`;
    }
  });

  async function loadSamples() {
    try {
      const res = await fetch("/samples");
      const data = await res.json();
      (data.samples || []).forEach((s) => {
        const opt = document.createElement("option");
        opt.value = s;
        opt.textContent = s;
        sampleSelect.appendChild(opt);
      });
    } catch {
      // ignore sample fetch errors
    }
  }

  function showError(msg) {
    errorBanner.textContent = msg;
    errorBanner.classList.remove("hidden");
  }

  function renderResult(data) {
    errorBanner.classList.add("hidden");
    resultCard.classList.remove("hidden");
    predictedGenre.textContent = (data.prediction || "unknown").toUpperCase();
    confidenceScore.textContent = data.confidence ? `${data.confidence}% confidence` : "";
    barsContainer.innerHTML = "";
    const top = data.top_genres || [];
    top.forEach((item) => {
      const row = document.createElement("div");
      row.className = "score-row";
      row.innerHTML = `<span>${item.genre}</span><div class="bar"><div class="fill" style="width:${item.confidence}%"></div></div><span>${item.confidence}%</span>`;
      barsContainer.appendChild(row);
    });
  }

  classifyBtn.addEventListener("click", async () => {
    if (!selectedFile) {
      showError("Please select an audio file first.");
      return;
    }
    const allowed = [".wav", ".mp3", ".ogg", ".flac", ".m4a"];
    const lower = selectedFile.name.toLowerCase();
    if (!allowed.some((ext) => lower.endsWith(ext))) {
      showError("Unsupported file format. Please upload .wav, .mp3, .ogg, .flac, or .m4a.");
      return;
    }
    classifyBtn.disabled = true;
    classifyBtn.textContent = "Classifying...";
    const form = new FormData();
    form.append("file", selectedFile);
    try {
      const res = await fetch("/predict", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Prediction failed");
      renderResult(data);
    } catch (err) {
      showError(err.message);
    } finally {
      classifyBtn.disabled = false;
      classifyBtn.textContent = "Classify Audio";
    }
  });

  sampleBtn.addEventListener("click", async () => {
    if (!sampleSelect.value) return;
    try {
      const res = await fetch(`/predict/sample/${encodeURIComponent(sampleSelect.value)}`, { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Sample prediction failed");
      renderResult(data);
    } catch (err) {
      showError(err.message);
    }
  });

  loadSamples();
});
