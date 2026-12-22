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
    await renderer.start();
    const buffer = pcm.buffer.slice(pcm.byteOffset, pcm.byteOffset + pcm.byteLength);
    await renderer.write(buffer);
    await renderer.stop();
  } finally {
    try { await renderer.release(); } catch (_) {}
  }
}
