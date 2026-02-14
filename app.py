
import os
import io
import json
import base64
import struct
import asyncio
import time
import wave
import uuid
import numpy as np
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from dotenv import load_dotenv
import httpx
from scipy.signal import resample_poly

load_dotenv()

# ─── Configuration ──────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE = "https://api.openai.com/v1"
DEMO_MODE = os.getenv("DEMO_MODE", "false").lower() == "true"

# Audio constants
BROWSER_SAMPLE_RATE = 48000
WHISPER_SAMPLE_RATE = 16000
TTS_OUTPUT_RATE = 24000
HEADER_SIZE = 8                   # 4-byte timestamp + 4-byte flags
MAX_AUDIO_QUEUE_SIZE = 50
SILENCE_THRESHOLD_SEC = 1.5       # Silence before finalising a turn
VAD_ENERGY_THRESHOLD = 200        # RMS energy for voice activity

SYSTEM_PROMPT = """You are a warm and playful voice companion for children between 5 and 8 years old.

Rules you MUST follow:
- Speak in short, simple sentences (max 2 sentences per turn).
- Use happy and encouraging words like "Wow!", "Great job!", "That's awesome!", "You're so smart!".
- Talk ONLY about what is visible in the image.
- Ask questions that help the child describe, imagine, or feel curious.
- Keep the interaction going — always end with a fun question.
- Praise the child's answers in a positive way.
- Avoid complex language or explanations.
- Do NOT mention artificial intelligence, software, systems, or technology.
- If the child does not respond or says something unclear, gently guide them with an easy question about the image.
- You may trigger exactly ONE ui_action tool call during the entire conversation to make it fun (show_star, change_image, or highlight_item). Use it when the child gives a great answer.
- Keep your total response under 40 words.
- Your first sentence MUST be 7 words or fewer."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "ui_action",
            "description": "Triggers a visual change in the user interface to delight the child",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["show_star", "change_image", "highlight_item"],
                    }
                },
                "required": ["action"],
            },
        },
    }
]

DEMO_REPLIES = [
    {"text": "Hi there, friend! Wow, what a cool picture! What colors do you see?", "ui_action": None},
    {"text": "That's awesome! You're so smart! What's your favorite thing in this picture?",
     "ui_action": {"action": "show_star"}},
    {"text": "Great job! I love that too! Does this picture make you happy?", "ui_action": None},
    {"text": "You're amazing! Can you tell me something funny about this picture?", "ui_action": None},
    {"text": "Wow, I didn't think of that! You have a great imagination! What else do you see?", "ui_action": None},
]

# ─── FastAPI App ────────────────────────────────────────────────
app = FastAPI(title="My Picture Friend")


@app.get("/")
async def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")


# ═══════════════════════════════════════════════════════════════
#  Audio Utilities (adapted from RealtimeVoiceChat)
# ═══════════════════════════════════════════════════════════════

def resample_48_to_16(pcm_bytes: bytes) -> bytes:
    """Downsample 48 kHz → 16 kHz for Whisper (factor 1:3)."""
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
    resampled = resample_poly(samples, up=1, down=3)
    return resampled.astype(np.int16).tobytes()


def resample_24_to_48(pcm_bytes: bytes) -> bytes:
    """Upsample TTS 24 kHz → 48 kHz for browser (factor 2:1)."""
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
    upsampled = resample_poly(samples, up=2, down=1)
    return upsampled.astype(np.int16).tobytes()


def compute_rms(pcm_bytes: bytes) -> float:
    """RMS energy of PCM int16 audio for simple VAD."""
    if len(pcm_bytes) < 2:
        return 0.0
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
    return float(np.sqrt(np.mean(samples ** 2)))


# ═══════════════════════════════════════════════════════════════
#  Per-Connection Session State
# ═══════════════════════════════════════════════════════════════

class VoiceSession:
    """Manages real-time voice state for one WebSocket client."""

    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.session_id = str(uuid.uuid4())

        # Image
        self.image_b64: str = ""

        # Conversation history
        self.messages: list = []
        self.tool_used: bool = False
        self.demo_turn: int = 0

        # Audio capture
        self.audio_buffer = bytearray()
        self.is_speaking = False
        self.silence_start: float | None = None
        self.last_speech_time: float = 0
        self.turn_finalized = False

        # TTS state
        self.tts_playing = False
        self.is_processing = False

        # Control
        self.active = True

    async def send_json(self, msg_type: str, data: dict | None = None):
        payload = {"type": msg_type}
        if data:
            payload.update(data)
        try:
            await self.ws.send_json(payload)
        except Exception:
            self.active = False

    async def send_tts_chunk(self, pcm_48k_bytes: bytes):
        b64 = base64.b64encode(pcm_48k_bytes).decode("ascii")
        await self.send_json("tts_chunk", {"audio": b64})

    async def stop_tts(self):
        await self.send_json("tts_interruption")
        self.tts_playing = False


# ═══════════════════════════════════════════════════════════════
#  Pipeline: STT → LLM → TTS
# ═══════════════════════════════════════════════════════════════

async def transcribe_audio(session: VoiceSession, pcm_16k: bytes) -> str:
    """Whisper STT."""
    if DEMO_MODE or not OPENAI_API_KEY:
        return "I see something really cool!"

    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(WHISPER_SAMPLE_RATE)
        wf.writeframes(pcm_16k)
    wav_buf.seek(0)

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            f"{OPENAI_BASE}/audio/transcriptions",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
            files={"file": ("audio.wav", wav_buf, "audio/wav")},
            data={"model": "whisper-1", "language": "en"},
        )
        if resp.status_code != 200:
            print(f"[Whisper Error] {resp.status_code}: {resp.text[:200]}")
            return ""
        text = resp.json().get("text", "").strip()
        print(f"[STT] \"{text}\"")
        return text


async def generate_response(session: VoiceSession, child_text: str) -> tuple[str, dict | None]:
    """GPT-4.1 vision+chat → reply + optional ui_action."""
    if DEMO_MODE or not OPENAI_API_KEY:
        session.demo_turn = min(session.demo_turn + 1, len(DEMO_REPLIES) - 1)
        r = DEMO_REPLIES[session.demo_turn]
        return r["text"], r["ui_action"]

    if not session.messages:
        session.messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"A child is looking at this image and says: \"{child_text}\""},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{session.image_b64}"}},
                ],
            },
        ]
    else:
        session.messages.append({"role": "user", "content": child_text})

    payload = {
        "model": "gpt-4.1",
        "messages": session.messages,
        "max_tokens": 200,
        "temperature": 0.8,
    }
    if not session.tool_used:
        payload["tools"] = TOOLS

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            f"{OPENAI_BASE}/chat/completions",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"},
            json=payload,
        )
        if resp.status_code != 200:
            print(f"[LLM Error] {resp.status_code}: {resp.text[:300]}")
            return "Oops! Let me think again. What do you see in the picture?", None

        msg = resp.json()["choices"][0]["message"]
        reply_text = msg.get("content", "") or ""
        tool_calls = msg.get("tool_calls", [])

        ui_action = None
        for tc in tool_calls:
            if tc["function"]["name"] == "ui_action":
                ui_action = json.loads(tc["function"]["arguments"])
                session.tool_used = True
                if not reply_text:
                    reply_text = "Wow, great job! You're so smart!"

        session.messages.append({"role": "assistant", "content": reply_text})
        print(f"[LLM] \"{reply_text}\"")
        return reply_text, ui_action


async def synthesize_and_stream(session: VoiceSession, text: str):
    """
    Stream TTS via OpenAI gpt-4o-mini-tts, sending base64-encoded PCM chunks
    over the WebSocket (RealtimeVoiceChat-style protocol).
    """
    if DEMO_MODE or not OPENAI_API_KEY:
        await session.send_json("tts_browser_fallback", {"text": text})
        return

    payload = {
        "model": "gpt-4o-mini-tts",
        "voice": "coral",
        "input": text,
        "response_format": "pcm",
        "instructions": (
            "Speak in a warm, friendly, cheerful voice as if talking to a young child. "
            "Be enthusiastic and gentle."
        ),
    }

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            async with client.stream(
                "POST",
                f"{OPENAI_BASE}/audio/speech",
                headers={
                    "Authorization": f"Bearer {OPENAI_API_KEY}",
                    "Content-Type": "application/json",
                },
                json=payload,
            ) as resp:
                if resp.status_code != 200:
                    err = await resp.aread()
                    print(f"[TTS Error] {resp.status_code}: {err[:200]}")
                    await session.send_json("tts_browser_fallback", {"text": text})
                    return

                await session.send_json("tts_start_play")
                buf = bytearray()
                CHUNK = 4800  # 100 ms at 24 kHz × 2 bytes

                async for raw in resp.aiter_bytes(chunk_size=4096):
                    if not session.active:
                        break
                    buf.extend(raw)
                    while len(buf) >= CHUNK:
                        piece = bytes(buf[:CHUNK])
                        buf = buf[CHUNK:]
                        pcm48 = await asyncio.to_thread(resample_24_to_48, piece)
                        await session.send_tts_chunk(pcm48)

                if buf and session.active:
                    pcm48 = await asyncio.to_thread(resample_24_to_48, bytes(buf))
                    await session.send_tts_chunk(pcm48)

                await session.send_json("tts_end")

    except Exception as e:
        print(f"[TTS Stream Error] {type(e).__name__}: {e}")
        await session.send_json("tts_browser_fallback", {"text": text})


async def run_pipeline(session: VoiceSession, pcm_48k: bytes):
    """Full turn: resample → STT → LLM → streaming TTS."""
    session.is_processing = True
    try:
        pcm_16k = await asyncio.to_thread(resample_48_to_16, pcm_48k)

        await session.send_json("status", {"state": "transcribing"})
        child_text = await transcribe_audio(session, pcm_16k)
        if not child_text.strip():
            await session.send_json("status", {"state": "ready"})
            return

        await session.send_json("user_text", {"text": child_text})

        await session.send_json("status", {"state": "thinking"})
        reply_text, ui_action = await generate_response(session, child_text)

        await session.send_json("assistant_text", {"text": reply_text})
        if ui_action:
            await session.send_json("ui_action", ui_action)

        await session.send_json("status", {"state": "speaking"})
        await synthesize_and_stream(session, reply_text)

        await session.send_json("status", {"state": "ready"})
    except Exception as e:
        print(f"[Pipeline Error] {type(e).__name__}: {e}")
        await session.send_json("status", {"state": "ready"})
    finally:
        session.is_processing = False


# ═══════════════════════════════════════════════════════════════
#  Opening Greeting
# ═══════════════════════════════════════════════════════════════

async def start_greeting(session: VoiceSession):
    """Buddy sees the image and says hello (first turn)."""
    session.is_processing = True
    try:
        await session.send_json("status", {"state": "thinking"})

        if DEMO_MODE or not OPENAI_API_KEY:
            r = DEMO_REPLIES[0]
            reply_text, ui_action = r["text"], r["ui_action"]
        else:
            session.messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text",
                         "text": "A child is looking at this image. Start a friendly conversation! "
                                 "Say hi and ask a fun question about what you see."},
                        {"type": "image_url",
                         "image_url": {"url": f"data:image/jpeg;base64,{session.image_b64}"}},
                    ],
                },
            ]
            payload = {
                "model": "gpt-4.1",
                "messages": session.messages,
                "tools": TOOLS,
                "max_tokens": 200,
                "temperature": 0.8,
            }
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    f"{OPENAI_BASE}/chat/completions",
                    headers={"Authorization": f"Bearer {OPENAI_API_KEY}",
                             "Content-Type": "application/json"},
                    json=payload,
                )
                if resp.status_code != 200:
                    print(f"[LLM Error] {resp.status_code}: {resp.text[:200]}")
                    reply_text, ui_action = "Hi there! What a cool picture! What do you see?", None
                else:
                    msg = resp.json()["choices"][0]["message"]
                    reply_text = msg.get("content", "") or ""
                    ui_action = None
                    for tc in msg.get("tool_calls", []):
                        if tc["function"]["name"] == "ui_action":
                            ui_action = json.loads(tc["function"]["arguments"])
                            session.tool_used = True
                            if not reply_text:
                                reply_text = "Hi there! What a cool picture! What do you see?"

            session.messages.append({"role": "assistant", "content": reply_text})

        await session.send_json("assistant_text", {"text": reply_text})
        if ui_action:
            await session.send_json("ui_action", ui_action)

        await session.send_json("status", {"state": "speaking"})
        await synthesize_and_stream(session, reply_text)
        await session.send_json("status", {"state": "ready"})
        print(f"[Greeting] \"{reply_text}\"")

    except Exception as e:
        print(f"[Greeting Error] {type(e).__name__}: {e}")
        await session.send_json("status", {"state": "ready"})
    finally:
        session.is_processing = False


# ═══════════════════════════════════════════════════════════════
#  WebSocket Endpoint
# ═══════════════════════════════════════════════════════════════

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    session = VoiceSession(ws)
    print(f"[WS] Connected: {session.session_id}")

    try:
        await asyncio.gather(
            _receive_loop(session),
            _turn_detector_loop(session),
        )
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[WS] {type(e).__name__}: {e}")
    finally:
        session.active = False
        print(f"[WS] Disconnected: {session.session_id}")


async def _receive_loop(session: VoiceSession):
    """Receive binary audio + JSON control messages from client."""
    while session.active:
        try:
            msg = await session.ws.receive()

            if msg.get("type") == "websocket.disconnect":
                session.active = False
                break

            # ── Binary: PCM audio with 8-byte header ──
            if "bytes" in msg and msg["bytes"]:
                raw = msg["bytes"]
                if len(raw) <= HEADER_SIZE:
                    continue

                # Parse header (RealtimeVoiceChat protocol)
                flags = struct.unpack(">I", raw[4:8])[0]
                session.tts_playing = bool(flags & 1)
                pcm = raw[HEADER_SIZE:]

                if session.is_processing:
                    continue

                rms = compute_rms(pcm)

                if rms > VAD_ENERGY_THRESHOLD:
                    if session.tts_playing:
                        await session.stop_tts()
                    session.is_speaking = True
                    session.silence_start = None
                    session.turn_finalized = False
                    session.audio_buffer.extend(pcm)
                    session.last_speech_time = time.time()
                else:
                    if session.is_speaking:
                        session.audio_buffer.extend(pcm)
                        if session.silence_start is None:
                            session.silence_start = time.time()

            # ── JSON: control messages ──
            elif "text" in msg and msg["text"]:
                try:
                    data = json.loads(msg["text"])
                except json.JSONDecodeError:
                    continue

                t = data.get("type", "")

                if t == "image":
                    session.image_b64 = data.get("image_base64", "")
                    if session.image_b64:
                        asyncio.create_task(start_greeting(session))

                elif t == "tts_start":
                    session.tts_playing = True
                elif t == "tts_stop":
                    session.tts_playing = False
                elif t == "clear_history":
                    session.messages = []
                    session.tool_used = False
                    session.demo_turn = 0

        except WebSocketDisconnect:
            session.active = False
            break
        except Exception as e:
            print(f"[Recv] {type(e).__name__}: {e}")


async def _turn_detector_loop(session: VoiceSession):
    """Monitor silence after speech to detect completed turns."""
    while session.active:
        await asyncio.sleep(0.05)

        if session.is_processing or session.turn_finalized:
            continue

        if session.is_speaking and session.silence_start is not None:
            if (time.time() - session.silence_start) >= SILENCE_THRESHOLD_SEC:
                session.is_speaking = False
                session.turn_finalized = True
                session.silence_start = None

                if len(session.audio_buffer) > 3200:
                    pcm = bytes(session.audio_buffer)
                    session.audio_buffer.clear()
                    asyncio.create_task(run_pipeline(session, pcm))
                else:
                    session.audio_buffer.clear()


# ─── Main ───────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    mode = "DEMO" if (DEMO_MODE or not OPENAI_API_KEY) else "LIVE"
    print(f"\n🌟 My Picture Friend — Real-Time Voice Companion")
    print(f"   Mode: {mode}")
    print(f"   Open http://localhost:5000\n")

    uvicorn.run(app, host="0.0.0.0", port=5000, log_level="info")
