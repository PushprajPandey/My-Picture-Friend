# 🌟 My Picture Friend

A warm, playful **real-time voice companion** for children aged 5–8.  
A child uploads a picture, and a friendly character named **Buddy** starts a live voice conversation about what's in the image — no buttons to press, just talk naturally!

---

## How It Works

```
Child uploads an image → clicks "Let's Talk!"
        ↓
WebSocket connection opens, mic starts streaming
        ↓
GPT-4.1 (vision) sees the image → generates a friendly greeting
        ↓
gpt-4o-mini-tts → streams audio chunks back in real time
        ↓
Child speaks naturally (always-on mic, no button)
        ↓
Voice activity detection → silence threshold → turn complete
        ↓
Audio resampled 48→16 kHz → Whisper STT → transcription
        ↓
GPT-4.1 responds → may trigger a fun UI action (⭐ stars!)
        ↓
TTS streams back → loop continues ~1 minute
```

## Features

| Feature | Details |
|---|---|
| **Real-Time Voice** | WebSocket streaming with AudioWorklet processors |
| **Always-On Mic** | No hold-to-talk — child speaks naturally |
| **Voice In** | Whisper-1 speech-to-text |
| **Voice Out** | gpt-4o-mini-tts streaming PCM with warm, child-friendly voice |
| **Vision + Chat** | GPT-4.1 with image understanding |
| **Turn Detection** | Energy-based VAD + configurable silence threshold |
| **Interruption** | Child can interrupt Buddy mid-sentence |
| **UI Actions** | `show_star` (floating stars ⭐), `highlight_item` (rainbow glow), `change_image` (shimmer) |
| **Demo Mode** | Works without API key using browser TTS fallback |
| **Kid-Safe** | Short sentences, positive praise, no complex language |

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Add your API key

```bash
cp .env.example .env
# Edit .env and paste your OpenAI key
```

### 3. Run

```bash
python app.py
```

Open **http://localhost:5000** in your browser.

### 4. Use

1. Drop or select an image on the upload area
2. Click **"Let's Talk! 🎤"**
3. Buddy greets the child based on what's in the image
4. **Just talk** — the mic is always on, no button needed
5. Buddy listens, responds, and asks fun questions!

## Architecture

```
┌──────── Browser ────────┐     ┌───────── Server (FastAPI) ──────────┐
│                          │     │                                      │
│  Mic → PCMWorklet        │────▶│  WebSocket /ws                       │
│  (Float32→Int16, 48kHz)  │     │    ↓                                 │
│  + 8-byte header         │     │  VAD (energy) + silence detection    │
│                          │     │    ↓                                 │
│                          │     │  Resample 48→16 kHz (scipy)          │
│                          │     │    ↓                                 │
│                          │     │  Whisper STT → child's text          │
│                          │     │    ↓                                 │
│                          │     │  GPT-4.1 (vision + chat + tools)     │
│                          │     │    ↓                                 │
│                          │     │  gpt-4o-mini-tts (streaming PCM)     │
│                          │     │    ↓                                 │
│  TTSPlaybackWorklet ◀────│◀────│  Upsample 24→48 kHz → base64 chunks │
│  (Int16→Float32→Speaker) │     │                                      │
└──────────────────────────┘     └──────────────────────────────────────┘
```

## Project Structure

```
├── app.py                          # FastAPI + WebSocket server (STT→LLM→TTS pipeline)
├── requirements.txt                # Python dependencies
├── .env.example                    # API key template
├── static/
│   ├── index.html                  # Kid-friendly UI
│   ├── style.css                   # Colorful, rounded design
│   ├── app.js                      # WebSocket client + AudioWorklet orchestration
│   ├── pcmWorkletProcessor.js      # Mic capture worklet (Float32→Int16)
│   └── ttsPlaybackProcessor.js     # TTS playback worklet (Int16 queue→Float32)
└── README.md
```

## WebSocket Protocol

### Binary (Client → Server)
Each frame: **8-byte header** + raw **PCM int16** audio at 48 kHz

| Bytes | Content |
|---|---|
| 0–3 | `uint32` timestamp (ms, big-endian) |
| 4–7 | `uint32` flags (bit 0 = `isTTSPlaying`) |
| 8+  | PCM int16 audio samples |

### JSON Messages

| Direction | Type | Description |
|---|---|---|
| Client → Server | `image` | Send image (base64) to start conversation |
| Client → Server | `tts_start` / `tts_stop` | Client TTS playback state |
| Client → Server | `clear_history` | Reset conversation |
| Server → Client | `status` | Pipeline state (`transcribing`, `thinking`, `speaking`, `ready`) |
| Server → Client | `user_text` | Transcribed child speech |
| Server → Client | `assistant_text` | Buddy's response text |
| Server → Client | `tts_chunk` | Base64-encoded PCM audio (48 kHz) |
| Server → Client | `tts_start_play` / `tts_end` | TTS stream boundaries |
| Server → Client | `tts_interruption` | Clear TTS buffer (child interrupted) |
| Server → Client | `ui_action` | Trigger visual effect (`show_star`, etc.) |
| Server → Client | `tts_browser_fallback` | Use browser TTS (demo mode) |

## Requirements

- Python 3.9+
- OpenAI API key with access to `gpt-4.1`, `whisper-1`, and `gpt-4o-mini-tts`
- Modern browser with microphone access (Chrome, Edge, Firefox)
- No API key? Set `DEMO_MODE=true` in `.env` to use browser TTS fallback
