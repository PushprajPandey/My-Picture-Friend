class TTSPlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.bufferQueue = [];
    this.readOffset = 0;
    this.samplesRemaining = 0;
    this.isPlaying = false;

    this.port.onmessage = (event) => {
      if (event.data && typeof event.data === "object" && event.data.type === "clear") {
        this.bufferQueue = [];
        this.readOffset = 0;
        this.samplesRemaining = 0;
        this.isPlaying = false;
        return;
      }
      // PCM chunk (Int16Array)
      this.bufferQueue.push(event.data);
      this.samplesRemaining += event.data.length;
    };
  }

  process(inputs, outputs) {
    const out = outputs[0][0];

    if (this.samplesRemaining === 0) {
      out.fill(0);
      if (this.isPlaying) {
        this.isPlaying = false;
        this.port.postMessage({ type: "ttsPlaybackStopped" });
      }
      return true;
    }

    if (!this.isPlaying) {
      this.isPlaying = true;
      this.port.postMessage({ type: "ttsPlaybackStarted" });
    }

    let idx = 0;
    while (idx < out.length && this.bufferQueue.length > 0) {
      const buf = this.bufferQueue[0];
      out[idx++] = buf[this.readOffset] / 32768;
      this.readOffset++;
      this.samplesRemaining--;

      if (this.readOffset >= buf.length) {
        this.bufferQueue.shift();
        this.readOffset = 0;
      }
    }
    while (idx < out.length) {
      out[idx++] = 0;
    }
    return true;
  }
}

registerProcessor("tts-playback-processor", TTSPlaybackProcessor);
