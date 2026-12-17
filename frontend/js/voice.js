/**
 * Voice Interaction Module (STT & TTS)
 * Supports Browser Web Speech API, Backend OpenAI / Local Whisper STT,
 * Browser Speech Synthesis, and Backend OpenAI / Local TTS.
 * Enforces explicit consent, no silent recording, non-overlapping playback,
 * resource cleanup, and editable transcripts by default.
 */

import { api } from "./api.js";
import { ui } from "./ui.js";

const PREFS_STORAGE_KEY = "ai_agent_voice_preferences";

const LANGUAGE_BCP47 = {
  auto: "",
  en: "en-US",
  hi: "hi-IN",
  mr: "mr-IN",
  es: "es-ES",
  fr: "fr-FR",
  de: "de-DE",
  ja: "ja-JP",
};

const DEFAULT_PREFS = {
  enabled: true,
  sttProvider: "browser",
  ttsProvider: "browser",
  language: "auto",
  voice: "",
  speed: 1.0,
  autoPlay: false,
  autoSend: false,
  skipCodeBlocks: true,
  skipUrls: true,
  skipCitations: true,
};

export function normalizeMarkdownForSpeech(text, opts = {}) {
  if (!text) return "";
  const { skipCodeBlocks = true, skipUrls = true, skipCitations = true } = opts;
  let out = String(text);
  if (skipCodeBlocks) {
    out = out.replace(/```[\s\S]*?```/g, " Code block omitted. ");
  } else {
    out = out.replace(/```/g, " ");
  }
  out = out.replace(/\[([^\]]+)\]\((https?:\/\/[^)]+)\)/g, "$1");
  if (skipUrls) out = out.replace(/https?:\/\/\S+/g, "");
  if (skipCitations) out = out.replace(/\[(?:S\d+|Source:[^\]]+)\]/gi, "");
  out = out.replace(/`([^`]+)`/g, "$1");
  out = out.replace(/^\s{0,3}#{1,6}\s+/gm, "");
  out = out.replace(/^\s*[-*+]\s+/gm, "");
  out = out.replace(/(\*\*|__|\*|_)/g, "");
  return out.replace(/\s+/g, " ").trim();
}

class VoiceService {
  constructor() {
    this.prefs = { ...DEFAULT_PREFS };
    this.capabilities = null;
    this.backendVoices = {};
    this.browserVoices = [];
    this.micState = "idle"; // idle | requesting_permission | recording | paused | processing | completed | error
    this.maxDurationSeconds = 120;

    // Recording state
    this._recognition = null;
    this._mediaRecorder = null;
    this._mediaStream = null;
    this._audioChunks = [];
    this._audioCtx = null;
    this._analyser = null;
    this._waveformRaf = null;
    this._timerInterval = null;
    this._recordedSeconds = 0;
    this._cancelled = false;
    this._transcribeAbort = null;

    // Playback state
    this._activeMessageId = null;
    this._activeAudio = null;
    this._activeObjectUrl = null;
    this._activeUtterance = null;
    this._playbackToken = 0;
    this._speakTimer = null;
    this._playbackState = "stopped"; // stopped | playing | paused
    this._lastSpokenText = "";
    this._onTranscript = null;
    this._onAutoSend = null;
    this._onPlaybackChange = null;

    this._loadPrefs();
  }

  _loadPrefs() {
    try {
      const saved = localStorage.getItem(PREFS_STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        this.prefs = { ...DEFAULT_PREFS, ...parsed };
      }
    } catch {
      this.prefs = { ...DEFAULT_PREFS };
    }
  }

  savePrefs(partial = {}) {
    this.prefs = { ...this.prefs, ...partial };
    try {
      localStorage.setItem(PREFS_STORAGE_KEY, JSON.stringify(this.prefs));
    } catch {
      // Ignore storage quota issues
    }
    this._applyMicVisibility();
  }

  hasBrowserSTT() {
    return typeof window !== "undefined" && Boolean(window.SpeechRecognition || window.webkitSpeechRecognition);
  }

  hasBrowserTTS() {
    return typeof window !== "undefined" && Boolean(window.speechSynthesis);
  }

  async init({ onTranscript, onAutoSend, onPlaybackChange } = {}) {
    this._onTranscript = onTranscript || null;
    this._onAutoSend = onAutoSend || null;
    this._onPlaybackChange = onPlaybackChange || null;

    // Load browser voices safely
    if (this.hasBrowserTTS()) {
      const refresh = () => {
        this.browserVoices = window.speechSynthesis.getVoices() || [];
        this.populateVoiceDropdown();
      };
      refresh();
      if (typeof window.speechSynthesis.addEventListener === "function") {
        window.speechSynthesis.addEventListener("voiceschanged", refresh);
      } else {
        window.speechSynthesis.onvoiceschanged = refresh;
      }
    }

    await this.loadCapabilities();
    this._applyMicVisibility();
  }

  async loadCapabilities() {
    try {
      const [providers, voicesData] = await Promise.all([
        api.get("/speech/providers"),
        api.get("/speech/voices"),
      ]);
      this.capabilities = providers;
      this.maxDurationSeconds = providers?.max_audio_duration_seconds || 120;
      this.backendVoices = voicesData?.voices || {};
      this.populateProviderControls(voicesData?.languages || []);
    } catch {
      // Keep browser-native defaults available if backend speech endpoints are unavailable
      this.populateProviderControls([]);
    }
  }

  populateProviderControls(languages = []) {
    const sttSel = document.getElementById("voice-stt-provider");
    const ttsSel = document.getElementById("voice-tts-provider");
    const langSel = document.getElementById("voice-language-select");

    if (sttSel) {
      sttSel.innerHTML = "";
      const sttList = this.capabilities?.stt_providers || [
        { id: "browser", name: "Browser Web Speech API", processing_mode: "browser", available: this.hasBrowserSTT() },
      ];
      sttList.forEach((p) => {
        const opt = document.createElement("option");
        opt.value = p.id;
        const available = p.id === "browser" ? this.hasBrowserSTT() : Boolean(p.available);
        const modeLabel = p.processing_mode ? ` [${p.processing_mode}]` : "";
        opt.textContent = `${p.name}${modeLabel}${available ? "" : " (unavailable)"}`;
        opt.disabled = !available;
        if (p.id === this.prefs.sttProvider) opt.selected = true;
        sttSel.appendChild(opt);
      });
      if (sttSel.selectedOptions.length === 0 || sttSel.selectedOptions[0].disabled) {
        const firstEnabled = Array.from(sttSel.options).find((o) => !o.disabled);
        if (firstEnabled) {
          firstEnabled.selected = true;
          this.prefs.sttProvider = firstEnabled.value;
        }
      }
    }

    if (ttsSel) {
      ttsSel.innerHTML = "";
      const ttsList = this.capabilities?.tts_providers || [
        { id: "browser", name: "Browser Speech Synthesis", processing_mode: "browser", available: this.hasBrowserTTS() },
      ];
      ttsList.forEach((p) => {
        const opt = document.createElement("option");
        opt.value = p.id;
        const available = p.id === "browser" ? this.hasBrowserTTS() : Boolean(p.available);
        const modeLabel = p.processing_mode ? ` [${p.processing_mode}]` : "";
        opt.textContent = `${p.name}${modeLabel}${available ? "" : " (unavailable)"}`;
        opt.disabled = !available;
        if (p.id === this.prefs.ttsProvider) opt.selected = true;
        ttsSel.appendChild(opt);
      });
      if (ttsSel.selectedOptions.length === 0 || ttsSel.selectedOptions[0].disabled) {
        const firstEnabled = Array.from(ttsSel.options).find((o) => !o.disabled);
        if (firstEnabled) {
          firstEnabled.selected = true;
          this.prefs.ttsProvider = firstEnabled.value;
        }
      }
    }

    if (langSel) {
      langSel.innerHTML = "";
      const langs = languages.length
        ? languages
        : [
            { code: "auto", label: "Auto-detect" },
            { code: "en", label: "English" },
            { code: "hi", label: "Hindi (हिन्दी)" },
            { code: "mr", label: "Marathi (मराठी)" },
            { code: "es", label: "Spanish (Español)" },
            { code: "fr", label: "French (Français)" },
            { code: "de", label: "German (Deutsch)" },
            { code: "ja", label: "Japanese (日本語)" },
          ];
      langs.forEach((l) => {
        const opt = document.createElement("option");
        opt.value = l.code;
        opt.textContent = l.label;
        if (l.code === this.prefs.language) opt.selected = true;
        langSel.appendChild(opt);
      });
    }

    this.populateVoiceDropdown();
  }

  populateVoiceDropdown() {
    const voiceSel = document.getElementById("voice-name-select");
    if (!voiceSel) return;
    voiceSel.innerHTML = "";

    const defaultOpt = document.createElement("option");
    defaultOpt.value = "";
    defaultOpt.textContent = "Default voice";
    voiceSel.appendChild(defaultOpt);

    if (this.prefs.ttsProvider === "browser") {
      const langPrefix = this.prefs.language && this.prefs.language !== "auto" ? this.prefs.language : "";
      const filtered = langPrefix
        ? this.browserVoices.filter((v) => (v.lang || "").toLowerCase().startsWith(langPrefix))
        : this.browserVoices;
      const list = filtered.length ? filtered : this.browserVoices;
      list.forEach((v) => {
        const opt = document.createElement("option");
        opt.value = v.voiceURI || v.name;
        opt.textContent = `${v.name} (${v.lang})`;
        if (opt.value === this.prefs.voice) opt.selected = true;
        voiceSel.appendChild(opt);
      });
    } else {
      const voices = this.backendVoices[this.prefs.ttsProvider] || [];
      voices.forEach((v) => {
        const opt = document.createElement("option");
        opt.value = v.id;
        opt.textContent = v.name || v.id;
        if (v.id === this.prefs.voice) opt.selected = true;
        voiceSel.appendChild(opt);
      });
    }
  }

  _applyMicVisibility() {
    const micBtn = document.getElementById("voice-mic-btn");
    if (micBtn) {
      micBtn.style.display = this.prefs.enabled ? "inline-flex" : "none";
    }
  }

  _setMicState(state, statusLabel = "") {
    this.micState = state;
    const micBtn = document.getElementById("voice-mic-btn");
    const bar = document.getElementById("voice-recording-bar");
    const labelEl = document.getElementById("voice-recording-status");
    const pauseBtn = document.getElementById("voice-pause-btn");

    if (micBtn) {
      micBtn.setAttribute("data-state", state);
      micBtn.classList.toggle("recording", state === "recording");
      micBtn.classList.toggle("processing", state === "processing" || state === "requesting_permission");
      micBtn.classList.toggle("error", state === "error");
    }

    const showBar = ["requesting_permission", "recording", "paused", "processing"].includes(state);
    if (bar) bar.style.display = showBar ? "flex" : "none";

    if (labelEl) {
      const defaultLabels = {
        idle: "Ready",
        requesting_permission: "Requesting microphone permission…",
        recording: "Recording…",
        paused: "Recording paused",
        processing: "Transcribing audio…",
        completed: "Transcription added",
        error: "Voice error",
      };
      labelEl.textContent = statusLabel || defaultLabels[state] || state;
    }

    if (pauseBtn) {
      const canPause = Boolean(this._mediaRecorder && typeof this._mediaRecorder.pause === "function");
      pauseBtn.style.display = canPause && (state === "recording" || state === "paused") ? "inline-flex" : "none";
      pauseBtn.textContent = state === "paused" ? "Resume" : "Pause";
    }
  }

  _formatTimer(sec) {
    const m = Math.floor(sec / 60).toString().padStart(2, "0");
    const s = Math.floor(sec % 60).toString().padStart(2, "0");
    return `${m}:${s}`;
  }

  _startTimer() {
    this._stopTimer();
    this._recordedSeconds = 0;
    const timerEl = document.getElementById("voice-recording-timer");
    if (timerEl) timerEl.textContent = "00:00";
    this._timerInterval = setInterval(() => {
      if (this.micState === "paused") return;
      this._recordedSeconds += 1;
      if (timerEl) timerEl.textContent = this._formatTimer(this._recordedSeconds);
      if (this._recordedSeconds >= this.maxDurationSeconds) {
        ui.showToast(`Maximum recording duration (${this.maxDurationSeconds}s) reached.`, "warning");
        this.stopRecording();
      }
    }, 1000);
  }

  _stopTimer() {
    if (this._timerInterval) {
      clearInterval(this._timerInterval);
      this._timerInterval = null;
    }
  }

  _startWaveform(stream) {
    const bars = document.querySelectorAll("#voice-waveform .wave-bar");
    if (!bars.length || typeof AudioContext === "undefined") return;
    try {
      this._audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const src = this._audioCtx.createMediaStreamSource(stream);
      this._analyser = this._audioCtx.createAnalyser();
      this._analyser.fftSize = 64;
      src.connect(this._analyser);
      const data = new Uint8Array(this._analyser.frequencyBinCount);

      const draw = () => {
        if (this.micState !== "recording" && this.micState !== "paused") return;
        this._analyser.getByteFrequencyData(data);
        bars.forEach((bar, idx) => {
          const val = this.micState === "paused" ? 8 : Math.max(15, Math.round((data[idx % data.length] / 255) * 100));
          bar.style.height = `${val}%`;
        });
        this._waveformRaf = requestAnimationFrame(draw);
      };
      draw();
    } catch {
      // Waveform visualization is optional
    }
  }

  _releaseMediaResources() {
    this._stopTimer();
    if (this._waveformRaf) {
      cancelAnimationFrame(this._waveformRaf);
      this._waveformRaf = null;
    }
    if (this._audioCtx) {
      this._audioCtx.close().catch(() => {});
      this._audioCtx = null;
      this._analyser = null;
    }
    if (this._mediaStream) {
      this._mediaStream.getTracks().forEach((t) => t.stop());
      this._mediaStream = null;
    }
    this._mediaRecorder = null;
  }

  async toggleRecording() {
    if (!this.prefs.enabled) {
      ui.showToast("Voice features are disabled in Voice Settings.", "info");
      return;
    }
    if (this.micState === "recording" || this.micState === "paused") {
      this.stopRecording();
      return;
    }
    if (this.micState === "processing" || this.micState === "requesting_permission") {
      this.cancelRecording();
      return;
    }
    await this.startRecording();
  }

  async startRecording() {
    this._cancelled = false;
    if (this.prefs.sttProvider === "browser") {
      if (!this.hasBrowserSTT()) {
        ui.showToast("Browser speech recognition is unavailable. Switch to a backend STT provider in Voice Settings.", "warning");
        this._setMicState("error", "Browser STT unavailable");
        return;
      }
      this._startBrowserRecognition();
      return;
    }
    await this._startMediaRecorder();
  }

  _startBrowserRecognition() {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    const recognition = new SpeechRec();
    this._recognition = recognition;
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.maxAlternatives = 1;
    const bcp47 = LANGUAGE_BCP47[this.prefs.language] || "";
    recognition.lang = bcp47 || navigator.language || "en-US";

    let finalTranscript = "";
    let lastInterim = "";
    let fatalError = false;
    this._setMicState("recording", `Listening (${recognition.lang})…`);
    this._startTimer();

    recognition.onresult = (event) => {
      let interim = "";
      for (let i = event.resultIndex; i < event.results.length; i += 1) {
        const chunk = event.results[i][0]?.transcript || "";
        if (event.results[i].isFinal) {
          finalTranscript += `${chunk} `;
          lastInterim = "";
        } else {
          interim += chunk;
        }
      }
      if (interim) lastInterim = interim;
      const preview = (finalTranscript + interim).trim();
      const labelEl = document.getElementById("voice-recording-status");
      if (labelEl && preview) {
        labelEl.textContent = preview.length > 60 ? `…${preview.slice(-60)}` : preview;
      }
    };

    recognition.onerror = (event) => {
      if (this._cancelled) return;
      fatalError = event.error !== "no-speech";
      const errMap = {
        "not-allowed": "Microphone permission was denied. Allow mic access in browser settings.",
        "service-not-allowed": "Browser speech service blocked. Try OpenAI or Whisper in Voice Settings.",
        "audio-capture": "No working microphone found. Check your selected audio input device.",
        "no-speech":
          "No speech detected. Check that your mic is unmuted/selected in browser & OS settings, or switch STT provider to OpenAI / Local Whisper in Voice Settings.",
        network: "Browser speech recognition failed to reach the speech service. Switch to OpenAI or Local Whisper.",
      };
      const msg = errMap[event.error] || `Speech recognition error: ${event.error}`;
      ui.showToast(msg, "error", 5500);
      this._stopTimer();
      this._setMicState("error", event.error === "no-speech" ? "No speech detected" : msg);
      setTimeout(() => {
        if (this.micState === "error") this._setMicState("idle");
      }, 2500);
    };

    recognition.onend = () => {
      this._stopTimer();
      this._recognition = null;
      if (this._cancelled) {
        this._setMicState("idle");
        return;
      }
      // Fall back to last interim text so short phrases aren't lost on quick stop
      const clean = (finalTranscript + lastInterim).trim();
      if (clean && !fatalError) {
        this._deliverTranscript(clean);
      } else if (this.micState === "recording") {
        ui.showToast("No speech was captured. Check mic input or try another STT provider.", "info", 4000);
        this._setMicState("idle");
      }
    };

    try {
      recognition.start();
    } catch (err) {
      ui.showToast(`Could not start microphone: ${err.message}`, "error");
      this._setMicState("idle");
    }
  }

  async _startMediaRecorder() {
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      ui.showToast("Audio recording is not supported in this browser (HTTPS or localhost required).", "error");
      return;
    }

    this._setMicState("requesting_permission");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      this._mediaStream = stream;
      this._audioChunks = [];

      const mimeCandidates = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg"];
      const supportedMime = mimeCandidates.find((m) => MediaRecorder.isTypeSupported?.(m)) || "";
      const recorder = supportedMime
        ? new MediaRecorder(stream, { mimeType: supportedMime })
        : new MediaRecorder(stream);

      this._mediaRecorder = recorder;
      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) this._audioChunks.push(ev.data);
      };
      recorder.onstop = async () => {
        const duration = this._recordedSeconds;
        const blobMime = recorder.mimeType || supportedMime || "audio/webm";
        const ext = blobMime.includes("mp4") ? ".m4a" : blobMime.includes("ogg") ? ".ogg" : ".webm";
        const blob = new Blob(this._audioChunks, { type: blobMime });
        this._releaseMediaResources();

        if (this._cancelled || blob.size === 0) {
          this._setMicState("idle");
          return;
        }
        await this.transcribeAudioFile(new File([blob], `recording${ext}`, { type: blobMime }), duration);
      };

      recorder.start(250);
      this._setMicState("recording", "Recording…");
      this._startTimer();
      this._startWaveform(stream);
    } catch (err) {
      this._releaseMediaResources();
      const msg =
        err.name === "NotAllowedError"
          ? "Microphone permission denied. Please allow access in your browser."
          : `Could not access microphone: ${err.message}`;
      ui.showToast(msg, "error");
      this._setMicState("error", msg);
      setTimeout(() => {
        if (this.micState === "error") this._setMicState("idle");
      }, 2000);
    }
  }

  togglePauseRecording() {
    if (!this._mediaRecorder) return;
    if (this._mediaRecorder.state === "recording" && typeof this._mediaRecorder.pause === "function") {
      this._mediaRecorder.pause();
      this._setMicState("paused");
    } else if (this._mediaRecorder.state === "paused" && typeof this._mediaRecorder.resume === "function") {
      this._mediaRecorder.resume();
      this._setMicState("recording");
    }
  }

  stopRecording() {
    if (this._recognition) {
      try {
        this._recognition.stop();
      } catch {
        this._setMicState("idle");
      }
      return;
    }
    if (this._mediaRecorder && this._mediaRecorder.state !== "inactive") {
      this._mediaRecorder.stop();
      return;
    }
    this._releaseMediaResources();
    this._setMicState("idle");
  }

  cancelRecording() {
    this._cancelled = true;
    if (this._transcribeAbort) {
      this._transcribeAbort.abort();
      this._transcribeAbort = null;
    }
    if (this._recognition) {
      try {
        this._recognition.abort();
      } catch {
        // Ignore abort errors
      }
      this._recognition = null;
    }
    if (this._mediaRecorder && this._mediaRecorder.state !== "inactive") {
      this._mediaRecorder.stop();
    } else {
      this._releaseMediaResources();
    }
    this._setMicState("idle");
    ui.showToast("Recording cancelled.", "info", 1500);
  }

  async transcribeAudioFile(file, durationSeconds = null) {
    if (!file) return;
    const provider = this.prefs.sttProvider === "browser" ? "openai" : this.prefs.sttProvider;
    const formData = new FormData();
    formData.append("file", file);
    formData.append("provider", provider);
    if (this.prefs.language && this.prefs.language !== "auto") {
      formData.append("language", this.prefs.language);
    } else {
      formData.append("language", "auto");
    }
    if (typeof durationSeconds === "number") {
      formData.append("duration_seconds", String(durationSeconds));
    }

    this._setMicState("processing", "Transcribing audio…");
    try {
      const result = await api.upload("/speech/transcribe", formData, { timeout: 65000 });
      if (result?.text) {
        this._deliverTranscript(result.text, result.detected_language);
      } else {
        ui.showToast("No speech detected in the audio.", "info");
        this._setMicState("idle");
      }
    } catch (err) {
      ui.showToast(`Transcription failed: ${err.message}`, "error");
      this._setMicState("error", err.message);
      setTimeout(() => {
        if (this.micState === "error") this._setMicState("idle");
      }, 2500);
    }
  }

  _deliverTranscript(text, detectedLang = null) {
    this._setMicState("completed");
    if (this._onTranscript) {
      this._onTranscript(text);
    }
    const langTag = detectedLang ? ` (${detectedLang})` : "";
    ui.showToast(`Transcription ready${langTag}.`, "success", 1800);
    if (this.prefs.autoSend && this._onAutoSend) {
      this._onAutoSend();
    }
    setTimeout(() => {
      if (this.micState === "completed") this._setMicState("idle");
    }, 600);
  }

  // -------------------------------------------------------------------------
  // Text-to-Speech (Browser Speech Synthesis & Backend Providers)
  // -------------------------------------------------------------------------
  _notifyPlayback(messageId, state) {
    this._activeMessageId = state === "stopped" ? null : messageId;
    this._playbackState = state;
    if (this._onPlaybackChange) {
      this._onPlaybackChange(this._activeMessageId, this._playbackState);
    }
  }

  stopPlayback() {
    // Invalidate any pending delayed speak() or in-flight backend TTS fetch
    this._playbackToken += 1;
    if (this._speakTimer) {
      clearTimeout(this._speakTimer);
      this._speakTimer = null;
    }

    if (this._activeUtterance) {
      this._activeUtterance.onend = null;
      this._activeUtterance.onerror = null;
      this._activeUtterance = null;
    }
    if (this.hasBrowserTTS()) {
      try {
        window.speechSynthesis.cancel();
      } catch {
        // Ignore cancel errors
      }
    }
    if (this._activeAudio) {
      this._activeAudio.onended = null;
      this._activeAudio.onerror = null;
      this._activeAudio.pause();
      this._activeAudio.src = "";
      this._activeAudio = null;
    }
    if (this._activeObjectUrl) {
      URL.revokeObjectURL(this._activeObjectUrl);
      this._activeObjectUrl = null;
    }
    this._notifyPlayback(null, "stopped");
  }

  pauseOrResumePlayback() {
    if (this._playbackState === "playing") {
      if (this._activeAudio) {
        this._activeAudio.pause();
        this._notifyPlayback(this._activeMessageId, "paused");
      } else if (this.hasBrowserTTS()) {
        window.speechSynthesis.pause();
        this._notifyPlayback(this._activeMessageId, "paused");
      }
    } else if (this._playbackState === "paused") {
      if (this._activeAudio) {
        this._activeAudio.play().catch(() => {});
        this._notifyPlayback(this._activeMessageId, "playing");
      } else if (this.hasBrowserTTS()) {
        window.speechSynthesis.resume();
        this._notifyPlayback(this._activeMessageId, "playing");
      }
    }
  }

  async playMessage(messageId, rawText, { isReplay = false } = {}) {
    if (!this.prefs.enabled) {
      ui.showToast("Voice features are disabled in Voice Settings.", "info");
      return;
    }
    // Toggle pause/resume on same active message unless replaying
    if (!isReplay && this._activeMessageId === messageId && this._playbackState !== "stopped") {
      this.pauseOrResumePlayback();
      return;
    }

    // Stop any previous playback & capture token for this playback session
    this.stopPlayback();
    const token = this._playbackToken;

    const speakable = normalizeMarkdownForSpeech(rawText, {
      skipCodeBlocks: this.prefs.skipCodeBlocks,
      skipUrls: this.prefs.skipUrls,
      skipCitations: this.prefs.skipCitations,
    });
    if (!speakable) {
      ui.showToast("Nothing speakable found in this message.", "info");
      return;
    }
    this._lastSpokenText = speakable;

    if (this.prefs.ttsProvider === "browser") {
      this._playBrowserTTS(messageId, speakable, token);
      return;
    }
    await this._playBackendTTS(messageId, rawText, token);
  }

  _playBrowserTTS(messageId, text, token) {
    if (!this.hasBrowserTTS()) {
      ui.showToast("Browser Speech Synthesis is not supported.", "warning");
      return;
    }
    const utterance = new SpeechSynthesisUtterance(text);
    this._activeUtterance = utterance;
    utterance.rate = Math.max(0.5, Math.min(2.0, Number(this.prefs.speed) || 1.0));

    const bcp47 = LANGUAGE_BCP47[this.prefs.language] || "";
    if (bcp47) utterance.lang = bcp47;

    if (this.prefs.voice) {
      const match = this.browserVoices.find(
        (v) => v.voiceURI === this.prefs.voice || v.name === this.prefs.voice
      );
      if (match) utterance.voice = match;
    }

    utterance.onend = () => {
      if (this._playbackToken !== token) return;
      this._activeUtterance = null;
      this._notifyPlayback(null, "stopped");
    };
    utterance.onerror = () => {
      if (this._playbackToken !== token) return;
      this._activeUtterance = null;
      this._notifyPlayback(null, "stopped");
    };

    this._notifyPlayback(messageId, "playing");
    // Short tick after speechSynthesis.cancel() avoids Chrome/Linux dropped or racing replay
    this._speakTimer = setTimeout(() => {
      this._speakTimer = null;
      if (this._playbackToken !== token) return;
      try {
        window.speechSynthesis.speak(utterance);
      } catch {
        this._notifyPlayback(null, "stopped");
      }
    }, 50);
  }

  async _playBackendTTS(messageId, rawText, token) {
    this._notifyPlayback(messageId, "playing");
    try {
      const blob = await api.postBlob("/speech/synthesize", {
        text: rawText,
        provider: this.prefs.ttsProvider,
        voice: this.prefs.voice || null,
        language: this.prefs.language !== "auto" ? this.prefs.language : null,
        speed: Number(this.prefs.speed) || 1.0,
        stream: false,
        normalize_markdown: true,
        skip_code_blocks: this.prefs.skipCodeBlocks,
        skip_urls: this.prefs.skipUrls,
        skip_citations: this.prefs.skipCitations,
      });
      // Ignore stale responses if the user stopped, replayed, or switched messages
      if (this._playbackToken !== token) return;

      const objectUrl = URL.createObjectURL(blob);
      this._activeObjectUrl = objectUrl;
      const audio = new Audio(objectUrl);
      this._activeAudio = audio;
      audio.playbackRate = Math.max(0.5, Math.min(2.0, Number(this.prefs.speed) || 1.0));
      audio.onended = () => {
        if (this._playbackToken !== token) return;
        this.stopPlayback();
      };
      audio.onerror = () => {
        if (this._playbackToken !== token) return;
        ui.showToast("Audio playback failed.", "error");
        this.stopPlayback();
      };
      await audio.play();
    } catch (err) {
      if (this._playbackToken !== token) return;
      ui.showToast(`Speech synthesis failed: ${err.message}`, "error");
      this.stopPlayback();
    }
  }
}

export const voice = new VoiceService();
