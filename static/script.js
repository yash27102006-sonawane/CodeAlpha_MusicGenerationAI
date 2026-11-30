const state = {
  selectedGenre: "classical",
  selectedMood: "relaxing",
  selectedDuration: 30,
  pollTimer: null,
  audioStatus: null,
};

const els = {
  toast: document.getElementById("toastBanner"),
  headerModelStatus: document.getElementById("headerModelStatus"),
  headerAudioStatus: document.getElementById("headerAudioStatus"),
  genreSelector: document.getElementById("genreSelector"),
  moodSelector: document.getElementById("moodSelector"),
  durationSelector: document.getElementById("durationSelector"),
  durationLabel: document.getElementById("durationLabel"),
  generateBtn: document.getElementById("generateBtn"),
  generateAnotherBtn: document.getElementById("generateAnotherBtn"),
  loadingPanel: document.getElementById("loadingPanel"),
  loadingStageTitle: document.getElementById("loadingStageTitle"),
  loadingMessage: document.getElementById("loadingMessage"),
  loadingPercent: document.getElementById("loadingPercent"),
  loadingBar: document.getElementById("loadingBar"),
  trainingMetricsRow: document.getElementById("trainingMetricsRow"),
  liveEpoch: document.getElementById("liveEpoch"),
  liveLoss: document.getElementById("liveLoss"),
  liveAcc: document.getElementById("liveAcc"),
  outputEmptyState: document.getElementById("outputEmptyState"),
  outputResultCard: document.getElementById("outputResultCard"),
  outGenre: document.getElementById("outGenre"),
  outMood: document.getElementById("outMood"),
  outDuration: document.getElementById("outDuration"),
  outNotes: document.getElementById("outNotes"),
  outPitchRange: document.getElementById("outPitchRange"),
  outTempo: document.getElementById("outTempo"),
  playerTrackTitle: document.getElementById("playerTrackTitle"),
  playPauseBtn: document.getElementById("playPauseBtn"),
  audioPlayer: document.getElementById("audioPlayer"),
  downloadMusicBtn: document.getElementById("downloadMusicBtn"),
  historyList: document.getElementById("historyList"),
};

function showToast(message, type = "info") {
  els.toast.textContent = message;
  els.toast.className = `toast ${type}`;
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => {
    els.toast.classList.add("hidden");
  }, 5500);
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = String(text ?? "");
  return div.innerHTML;
}

function syncPlayPauseButton() {
  if (!els.audioPlayer.src) {
    els.playPauseBtn.disabled = true;
    els.playPauseBtn.innerHTML = "&#9654; Play";
    return;
  }
  els.playPauseBtn.disabled = false;
  els.playPauseBtn.innerHTML = els.audioPlayer.paused ? "&#9654; Play" : "&#10074;&#10074; Pause";
}

function renderStatusHeader(data) {
  const model = data.model || {};
  const job = data.job || {};

  if (job.running) {
    els.headerModelStatus.textContent = job.stage === "training" ? "Auto-Training LSTM..." : "Composing...";
    els.headerModelStatus.className = "badge badge-busy";
  } else if (model.is_trained) {
    els.headerModelStatus.textContent = `Trained (${model.backend || "LSTM"})`;
    els.headerModelStatus.className = "badge badge-ok";
  } else {
    els.headerModelStatus.textContent = "Auto-Trains on First Run";
    els.headerModelStatus.className = "badge badge-warn";
  }

  state.audioStatus = data.audio || {};
  if (state.audioStatus.available) {
    els.headerAudioStatus.textContent = state.audioStatus.mp3_available
      ? `MP3 / WAV Ready`
      : `WAV Ready (${state.audioStatus.renderer})`;
    els.headerAudioStatus.className = "badge badge-ok";
  } else {
    els.headerAudioStatus.textContent = "Unavailable";
    els.headerAudioStatus.className = "badge badge-warn";
  }
}

function renderJobProgress(job) {
  if (!job) return;

  if (job.running) {
    els.generateBtn.disabled = true;
    els.generateAnotherBtn.disabled = true;
    els.loadingPanel.classList.remove("hidden");

    const stageTitles = {
      checking_model: "Checking Saved LSTM Model...",
      preprocessing: "Preparing Built-in Musical Sequences...",
      training: "Auto-Training LSTM Model...",
      generating: "Generating Original Music...",
      rendering: "Rendering Playable Audio...",
    };
    els.loadingStageTitle.textContent = stageTitles[job.stage] || "Working...";
    els.loadingMessage.textContent = job.message || "Please wait...";
    const pct = Number(job.progress_percent || 0);
    els.loadingPercent.textContent = `${pct}%`;
    els.loadingBar.style.width = `${pct}%`;

    if (job.total_epochs && job.total_epochs > 0) {
      els.trainingMetricsRow.classList.remove("hidden");
      els.liveEpoch.textContent = `${job.epoch || 0}/${job.total_epochs}`;
      els.liveLoss.textContent = job.loss != null ? Number(job.loss).toFixed(4) : "—";
      els.liveAcc.textContent =
        job.accuracy != null ? `${(Number(job.accuracy) * 100).toFixed(1)}%` : "—";
    } else {
      els.trainingMetricsRow.classList.add("hidden");
    }
  } else {
    els.generateBtn.disabled = false;
    els.generateAnotherBtn.disabled = false;
    els.loadingPanel.classList.add("hidden");
  }
}

function renderGeneratedTrack(item) {
  if (!item || !item.audio_url) return;

  els.outputEmptyState.classList.add("hidden");
  els.outputResultCard.classList.remove("hidden");

  els.outGenre.textContent = item.genre || "—";
  els.outMood.textContent = item.mood || "—";
  els.outDuration.textContent = item.duration_seconds != null ? `${item.duration_seconds}s` : "—";
  els.outNotes.textContent = item.generated_tokens_count ?? "—";
  els.outPitchRange.textContent = item.pitch_range || "—";
  els.outTempo.textContent = item.tempo_bpm ? `${item.tempo_bpm} BPM` : "—";

  els.playerTrackTitle.textContent = item.audio_filename || `${item.genre} (${item.mood})`;
  if (els.audioPlayer.getAttribute("data-track-id") !== item.id) {
    els.audioPlayer.setAttribute("data-track-id", item.id);
    els.audioPlayer.src = item.audio_url;
    els.audioPlayer.load();
  }
  syncPlayPauseButton();

  els.downloadMusicBtn.href = item.download_url;
  els.downloadMusicBtn.textContent = `Download Music (${item.audio_format || "WAV"})`;
}

function renderHistory(history) {
  if (!Array.isArray(history) || history.length === 0) {
    els.historyList.innerHTML = '<li class="empty-state">No tracks generated yet.</li>';
    return;
  }

  els.historyList.innerHTML = history
    .map((item) => {
      return `
        <li class="history-item">
          <div class="item-main">
            <div class="item-title">${escapeHtml(item.audio_filename)}</div>
            <div class="item-meta">
              ${escapeHtml(item.genre || "classical")} &bull; ${escapeHtml(item.mood || "relaxing")} &bull; ${item.duration_seconds ?? "—"}s
            </div>
          </div>
          <div class="history-actions">
            <audio controls preload="none" src="${escapeHtml(item.audio_url)}" style="height:32px; max-width:200px;"></audio>
            <a class="btn btn-ghost" href="${escapeHtml(item.download_url)}" download>
              Download
            </a>
          </div>
        </li>
      `;
    })
    .join("");
}

async function fetchStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    renderStatusHeader(data);
    renderJobProgress(data.job);
    renderHistory(data.history);

    if (data.job && data.job.latest_result) {
      renderGeneratedTrack(data.job.latest_result);
    } else if (data.history && data.history.length > 0 && els.outputResultCard.classList.contains("hidden")) {
      renderGeneratedTrack(data.history[0]);
    }

    if (data.job && data.job.running) {
      startPolling();
    }
  } catch (err) {
    showToast(`Could not load studio status: ${err.message}`, "error");
  }
}

function startPolling() {
  if (state.pollTimer) return;
  state.pollTimer = setInterval(async () => {
    try {
      const res = await fetch("/api/job/status");
      const data = await res.json();
      renderJobProgress(data.job);
      renderHistory(data.history);
      renderStatusHeader({ model: data.model, job: data.job, audio: state.audioStatus });

      if (!data.job.running) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        await fetchStatus();

        if (data.job.stage === "completed" && data.job.latest_result) {
          renderGeneratedTrack(data.job.latest_result);
          showToast(`Generated ${data.job.latest_result.audio_filename} successfully!`, "success");
        } else if (data.job.stage === "failed") {
          showToast(data.job.message || "Music generation failed.", "error");
        }
      }
    } catch (err) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      els.generateBtn.disabled = false;
      els.generateAnotherBtn.disabled = false;
    }
  }, 850);
}

async function triggerGeneration() {
  try {
    const res = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        genre: state.selectedGenre,
        mood: state.selectedMood,
        duration: state.selectedDuration,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      showToast(data.error || "Could not start music generation.", "error");
      return;
    }
    renderJobProgress(data.job);
    startPolling();
  } catch (err) {
    showToast(`Request error: ${err.message}`, "error");
  }
}

els.genreSelector.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-genre]");
  if (!btn) return;
  state.selectedGenre = btn.dataset.genre;
  els.genreSelector.querySelectorAll(".option-card").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
});

els.moodSelector.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-mood]");
  if (!btn) return;
  state.selectedMood = btn.dataset.mood;
  els.moodSelector.querySelectorAll(".option-card").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
});

els.durationSelector.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-duration]");
  if (!btn) return;
  state.selectedDuration = Number(btn.dataset.duration);
  els.durationLabel.textContent = `${state.selectedDuration} seconds`;
  els.durationSelector.querySelectorAll(".dur-btn").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
});

els.playPauseBtn.addEventListener("click", () => {
  if (!els.audioPlayer.src) return;
  if (els.audioPlayer.paused) {
    els.audioPlayer.play().catch(() => {});
  } else {
    els.audioPlayer.pause();
  }
});

els.audioPlayer.addEventListener("play", syncPlayPauseButton);
els.audioPlayer.addEventListener("pause", syncPlayPauseButton);
els.audioPlayer.addEventListener("ended", syncPlayPauseButton);

els.generateBtn.addEventListener("click", triggerGeneration);
els.generateAnotherBtn.addEventListener("click", triggerGeneration);

fetchStatus();
