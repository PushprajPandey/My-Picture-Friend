
(() => {
  "use strict";

  // ─── Constants ────────────────────────────────────────────
  const BATCH_SAMPLES = 2048;       // Batch size per WebSocket frame
  const HEADER_BYTES = 8;           // 4-byte timestamp + 4-byte flags
  const WS_URL = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`;

  // ─── DOM ──────────────────────────────────────────────────
  const $ = (s) => document.getElementById(s);
  const screenStart = $("screen-start");
  const screenChat = $("screen-chat");
  const uploadArea = $("upload-area");
  const fileInput = $("file-input");
  const previewWrap = $("preview-wrap");
  const previewImg = $("preview-img");
  const btnStart = $("btn-start");
  const chatImage = $("chat-image");
  const messagesEl = $("messages");
  const statusDot = $("status-dot");
  const statusText = $("status-text");
  const micIndicator = $("mic-indicator");
  const starOverlay = $("star-overlay");
  const highlightOverlay = $("highlight-overlay");
  const starsContainer = $("stars-container");

  // ─── State ────────────────────────────────────────────────
  let imageBase64 = "";
  let ws = null;
  let audioContext = null;
  let micStream = null;
  let pcmWorkletNode = null;
  let ttsWorkletNode = null;
  let isTTSPlaying = false;
  let batchBuffer = new Int16Array(0);

  // ═══════════════════════════════════════════════════════════
  //  IMAGE UPLOAD
  // ═══════════════════════════════════════════════════════════

  uploadArea.addEventListener("click", () => fileInput.click());
  uploadArea.addEventListener("dragover", (e) => { e.preventDefault(); uploadArea.style.borderColor = "#ff8c42"; });
  uploadArea.addEventListener("dragleave", () => { uploadArea.style.borderColor = ""; });
  uploadArea.addEventListener("drop", (e) => {
    e.preventDefault();
    uploadArea.style.borderColor = "";
    if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length) handleFile(fileInput.files[0]);
  });

  function handleFile(file) {
    if (!file.type.startsWith("image/")) return;
    const reader = new FileReader();
    reader.onload = (e) => {
      imageBase64 = e.target.result.split(",")[1];
      previewImg.src = e.target.result;
      previewWrap.classList.remove("hidden");
      uploadArea.classList.add("hidden");
    };
    reader.readAsDataURL(file);
  }

  // ═══════════════════════════════════════════════════════════
  //  START CONVERSATION
  // ═══════════════════════════════════════════════════════════

  btnStart.addEventListener("click", async () => {
    if (!imageBase64) return;

    screenStart.classList.remove("active");
    screenChat.classList.add("active");
    chatImage.src = previewImg.src;

    setStatus("connecting", "Connecting…");

    try {
      await initAudio();
      connectWebSocket();
    } catch (err) {
      console.error("Init error:", err);
      setStatus("error", "Mic access needed!");
    }
  });

  // ═══════════════════════════════════════════════════════════
  //  AUDIO INIT (adapted from RealtimeVoiceChat)
  // ═══════════════════════════════════════════════════════════

  async function initAudio() {
    // Create AudioContext at 48 kHz
    audioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 48000 });

    // ── PCM Capture Worklet ──
    await audioContext.audioWorklet.addModule("/static/pcmWorkletProcessor.js");
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        sampleRate: { ideal: 48000 },
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    const micSource = audioContext.createMediaStreamSource(micStream);
    pcmWorkletNode = new AudioWorkletNode(audioContext, "pcm-worklet-processor");

    pcmWorkletNode.port.onmessage = (e) => {
      const int16 = new Int16Array(e.data);
      onMicData(int16);
    };

    micSource.connect(pcmWorkletNode);
    pcmWorkletNode.connect(audioContext.destination); // required for worklet to run

    // ── TTS Playback Worklet ──
    await audioContext.audioWorklet.addModule("/static/ttsPlaybackProcessor.js");
    ttsWorkletNode = new AudioWorkletNode(audioContext, "tts-playback-processor");

    ttsWorkletNode.port.onmessage = (e) => {
      if (e.data.type === "ttsPlaybackStarted") {
        isTTSPlaying = true;
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: "tts_start" }));
        }
      } else if (e.data.type === "ttsPlaybackStopped") {
        isTTSPlaying = false;
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: "tts_stop" }));
        }
      }
    };

    ttsWorkletNode.connect(audioContext.destination);
  }

  // ═══════════════════════════════════════════════════════════
  //  MIC DATA → BATCH → WEBSOCKET (RealtimeVoiceChat protocol)
  // ═══════════════════════════════════════════════════════════

  function onMicData(int16) {
    // Accumulate samples into batches
    const combined = new Int16Array(batchBuffer.length + int16.length);
    combined.set(batchBuffer);
    combined.set(int16, batchBuffer.length);
    batchBuffer = combined;

    // Send complete batches
    while (batchBuffer.length >= BATCH_SAMPLES) {
      const batch = batchBuffer.slice(0, BATCH_SAMPLES);
      batchBuffer = batchBuffer.slice(BATCH_SAMPLES);
      sendAudioBatch(batch);
    }
  }

  function sendAudioBatch(int16Batch) {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;

    // Build 8-byte header: [4-byte timestamp ms][4-byte flags]
    const header = new ArrayBuffer(HEADER_BYTES);
    const view = new DataView(header);
    view.setUint32(0, Date.now() & 0xFFFFFFFF, false);   // timestamp
    view.setUint32(4, isTTSPlaying ? 1 : 0, false);       // flags: bit 0 = isTTSPlaying

    // Combine header + PCM
    const pcmBytes = int16Batch.buffer;
    const frame = new Uint8Array(HEADER_BYTES + pcmBytes.byteLength);
    frame.set(new Uint8Array(header), 0);
    frame.set(new Uint8Array(pcmBytes), HEADER_BYTES);

    ws.send(frame.buffer);
  }

  // ═══════════════════════════════════════════════════════════
  //  WEBSOCKET (JSON + binary)
  // ═══════════════════════════════════════════════════════════

  function connectWebSocket() {
    ws = new WebSocket(WS_URL);
    ws.binaryType = "arraybuffer";

    ws.onopen = () => {
      console.log("[WS] Connected");
      setStatus("thinking", "Buddy is looking at the picture…");

      // Send image to start conversation
      ws.send(JSON.stringify({
        type: "image",
        image_base64: imageBase64,
      }));
    };

    ws.onmessage = (event) => {
      if (typeof event.data === "string") {
        handleJsonMessage(JSON.parse(event.data));
      }
      // Binary messages not expected from server (we use base64 in JSON)
    };

    ws.onclose = () => {
      console.log("[WS] Closed");
      setStatus("error", "Disconnected");
    };

    ws.onerror = (err) => {
      console.error("[WS] Error:", err);
    };
  }

  function handleJsonMessage(data) {
    switch (data.type) {

      // ── Status updates ──
      case "status":
        switch (data.state) {
          case "transcribing":
            setStatus("listening", "Understanding you…");
            micIndicator.classList.remove("active");
            break;
          case "thinking":
            setStatus("thinking", "Buddy is thinking…");
            break;
          case "speaking":
            setStatus("speaking", "Buddy is talking…");
            break;
          case "ready":
            setStatus("ready", "Your turn! Just start talking 🎤");
            micIndicator.classList.add("active");
            break;
        }
        break;

      // ── Chat messages ──
      case "user_text":
        addMessage("child", data.text);
        break;

      case "assistant_text":
        addMessage("buddy", data.text);
        break;

      // ── TTS audio streaming (RealtimeVoiceChat protocol) ──
      case "tts_start_play":
        // Server is about to send audio chunks
        break;

      case "tts_chunk": {
        // Base64-encoded PCM int16 at 48 kHz
        const raw = atob(data.audio);
        const bytes = new Uint8Array(raw.length);
        for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
        const int16 = new Int16Array(bytes.buffer);
        ttsWorkletNode.port.postMessage(int16);
        break;
      }

      case "tts_end":
        // All chunks sent; playback continues from worklet buffer
        break;

      case "tts_interruption":
        // Server tells us to stop TTS immediately
        ttsWorkletNode.port.postMessage({ type: "clear" });
        isTTSPlaying = false;
        break;

      // ── Demo fallback: use browser TTS ──
      case "tts_browser_fallback":
        browserSpeak(data.text);
        break;

      // ── UI actions ──
      case "ui_action":
        triggerUiAction(data);
        break;
    }
  }

  // ═══════════════════════════════════════════════════════════
  //  BROWSER TTS FALLBACK (demo mode)
  // ═══════════════════════════════════════════════════════════

  function browserSpeak(text) {
    if (!window.speechSynthesis) return;
    const utter = new SpeechSynthesisUtterance(text);
    utter.rate = 0.9;
    utter.pitch = 1.2;
    utter.onend = () => setStatus("ready", "Your turn! Just start talking 🎤");
    speechSynthesis.speak(utter);
  }

  // ═══════════════════════════════════════════════════════════
  //  UI ACTIONS (show_star, highlight_item, change_image)
  // ═══════════════════════════════════════════════════════════

  function triggerUiAction(data) {
    switch (data.action) {
      case "show_star":
        triggerStars();
        break;
      case "highlight_item":
        triggerHighlight();
        break;
      case "change_image":
        triggerShimmer();
        break;
    }
  }

  function triggerStars() {
    starOverlay.classList.remove("hidden", "show");
    void starOverlay.offsetWidth;
    starOverlay.classList.add("show");
    setTimeout(() => starOverlay.classList.remove("show"), 2000);

    const emojis = ["⭐", "🌟", "✨", "💫", "🌈"];
    for (let i = 0; i < 12; i++) {
      setTimeout(() => {
        const el = document.createElement("div");
        el.className = "floating-star";
        el.textContent = emojis[Math.floor(Math.random() * emojis.length)];
        el.style.left = Math.random() * 100 + "vw";
        el.style.bottom = "0";
        el.style.fontSize = 1.5 + Math.random() * 1.5 + "rem";
        starsContainer.appendChild(el);
        setTimeout(() => el.remove(), 2600);
      }, i * 150);
    }
  }

  function triggerHighlight() {
    highlightOverlay.classList.remove("hidden", "show");
    void highlightOverlay.offsetWidth;
    highlightOverlay.classList.add("show");
    setTimeout(() => highlightOverlay.classList.remove("show"), 2200);
  }

  function triggerShimmer() {
    const frame = $("image-frame");
    frame.style.transition = "transform 0.6s ease, box-shadow 0.6s ease";
    frame.style.transform = "scale(1.05) rotate(1deg)";
    frame.style.boxShadow = "0 12px 50px rgba(255,140,66,0.35)";
    setTimeout(() => { frame.style.transform = ""; frame.style.boxShadow = ""; }, 1200);
  }

  // ═══════════════════════════════════════════════════════════
  //  HELPERS
  // ═══════════════════════════════════════════════════════════

  function addMessage(sender, text) {
    const div = document.createElement("div");
    div.className = `msg ${sender}`;

    const label = document.createElement("div");
    label.className = "sender";
    label.textContent = sender === "buddy" ? "🧸 Buddy" : "🧒 You";

    const body = document.createElement("div");
    body.textContent = text;

    div.appendChild(label);
    div.appendChild(body);
    messagesEl.appendChild(div);
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function setStatus(state, label) {
    statusDot.className = "status-dot " + state;
    statusText.textContent = label;
  }
})();
