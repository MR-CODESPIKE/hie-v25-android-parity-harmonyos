import { audio } from '@kit.AudioKit';

/** 16 kHz mono PCM capture, capped at 30 seconds to bound memory. */
export async function recordForAsr(maxSeconds: number = 20): Promise<Int16Array> {
  const options: audio.AudioCapturerOptions = {
    streamInfo: {
      samplingRate: audio.AudioSamplingRate.SAMPLE_RATE_16000,
      channels: audio.AudioChannel.CHANNEL_1,
      sampleFormat: audio.AudioSampleFormat.SAMPLE_FORMAT_S16LE,
      encodingType: audio.AudioEncodingType.ENCODING_TYPE_RAW
    },
    capturerInfo: { source: audio.SourceType.SOURCE_TYPE_MIC, capturerFlags: 0 }
  };
  const capturer = await audio.createAudioCapturer(options);
  const chunks: ArrayBuffer[] = [];
  let total = 0;
  try {
    await capturer.start();
    const deadline = Date.now() + Math.max(1, Math.min(maxSeconds, 30)) * 1000;
    while (Date.now() < deadline && total < 16000 * 30 * 2) {
      const chunk = await capturer.read(8192, true);
      if (chunk.byteLength === 0) break;
      chunks.push(chunk);
      total += chunk.byteLength;
    }
  } finally {
    try { await capturer.stop(); } catch (_) {}
    try { await capturer.release(); } catch (_) {}
  }
  const joined = new ArrayBuffer(total);
  const dst = new Uint8Array(joined);
  let offset = 0;
  for (const chunk of chunks) { dst.set(new Uint8Array(chunk), offset); offset += chunk.byteLength; }
  return new Int16Array(joined);
}

/** Plays mono signed 16-bit PCM returned by the Rust Hausa TTS engine. */
let playing = 0;
export function stopPlayback(): void { playing++; }

export async function playPcm16(pcm: Int16Array, sampleRate: number): Promise<void> {
  const renderer = await audio.createAudioRenderer({
    streamInfo: {
      samplingRate: sampleRate as audio.AudioSamplingRate,
      channels: audio.AudioChannel.CHANNEL_1,
      sampleFormat: audio.AudioSampleFormat.SAMPLE_FORMAT_S16LE,
      encodingType: audio.AudioEncodingType.ENCODING_TYPE_RAW
    },
    rendererInfo: { usage: audio.StreamUsage.STREAM_USAGE_MUSIC, rendererFlags: 0 }
  });
  try {
    const mine = ++playing;
    await renderer.start();
    const buffer = pcm.buffer.slice(pcm.byteOffset, pcm.byteOffset + pcm.byteLength);
    const step = renderer.getBufferSizeSync();
    for (let at = 0; at < buffer.byteLength && mine === playing; at += step) {
      await renderer.write(buffer.slice(at, Math.min(at + step, buffer.byteLength)));
    }
    await renderer.drain();
    await renderer.stop();
  } finally {
    try { await renderer.release(); } catch (_) {}
  }
}

/** Records while keepGoing() is true (30 s at most) and reports the audio so far about every 1.5 s. */
export async function recordWhile(keepGoing: () => boolean, soFar: (pcm: Int16Array) => void): Promise<Int16Array> {
  const capturer = await audio.createAudioCapturer({
    streamInfo: { samplingRate: audio.AudioSamplingRate.SAMPLE_RATE_16000, channels: audio.AudioChannel.CHANNEL_1,
      sampleFormat: audio.AudioSampleFormat.SAMPLE_FORMAT_S16LE, encodingType: audio.AudioEncodingType.ENCODING_TYPE_RAW },
    capturerInfo: { source: audio.SourceType.SOURCE_TYPE_MIC, capturerFlags: 0 }
  });
  const all = new Uint8Array(16000 * 2 * 30);
  let total = 0;
  let shown = 0;
  try {
    await capturer.start();
    while (keepGoing() && total < all.length) {
      const chunk = new Uint8Array(await capturer.read(3200, true));
      const part = chunk.subarray(0, Math.min(chunk.length, all.length - total));
      all.set(part, total);
      total += part.length;
      if (total - shown >= 48000) { shown = total; soFar(new Int16Array(all.buffer.slice(0, total - total % 2))); }
    }
  } finally {
    try { await capturer.stop(); } catch (_) {}
    try { await capturer.release(); } catch (_) {}
  }
  return new Int16Array(all.buffer.slice(0, total - total % 2));
}
