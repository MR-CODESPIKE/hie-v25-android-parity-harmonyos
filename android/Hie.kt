// Sample Kotlin wrapper using JNA (no C glue needed). Untested sketch.
//
// app/build.gradle:  implementation("net.java.dev.jna:jna:5.14.0@aar")
// Copy libhie.so into app/src/main/jniLibs/armeabi-v7a/ and arm64-v8a/.
// Copy the model files (crop.hie, asr.hpk, asr_vocab.txt, the TTS folder) to the app's files dir.
package hie

import android.graphics.Bitmap
import com.sun.jna.Library
import com.sun.jna.Native
import com.sun.jna.Pointer

interface HieC : Library {
    fun hie_last_error(): String?
    fun hie_crop_open(path: String, threads: Int): Pointer?
    fun hie_crop_close(h: Pointer)
    fun hie_crop_class_count(h: Pointer): Int
    fun hie_crop_label(h: Pointer, index: Int): String?
    fun hie_crop_classify(h: Pointer, rgb: ByteArray, width: Int, height: Int, out: FloatArray, outLen: Int): Int
    fun hie_asr_open(model: String, vocab: String, threads: Int): Pointer?
    fun hie_asr_close(h: Pointer)
    fun hie_asr_transcribe(h: Pointer, pcm: ShortArray, samples: Int, out: ByteArray, cap: Int): Int
    fun hie_tts_open(dir: String, threads: Int): Pointer?
    fun hie_tts_close(h: Pointer)
    fun hie_tts_synth(h: Pointer, text: String, speaker: Int, steps: Int, speed: Float, seed: Int): Int
    fun hie_tts_audio(h: Pointer): Pointer?
    fun hie_tts_sample_rate(): Int
}

private val lib: HieC = Native.load("hie", HieC::class.java)

private fun fail(what: String): Nothing = throw IllegalStateException("$what: ${lib.hie_last_error()}")

class CropModel(path: String, threads: Int = 2) : AutoCloseable {
    private val h = lib.hie_crop_open(path, threads) ?: fail("open crop model")
    private val n = lib.hie_crop_class_count(h)

    /** Returns (label, probability) pairs, best first. Pass a bitmap of roughly 224-512 px for best results. */
    fun classify(bitmap: Bitmap, top: Int = 3): List<Pair<String, Float>> {
        val px = IntArray(bitmap.width * bitmap.height)
        bitmap.getPixels(px, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
        val rgb = ByteArray(px.size * 3)
        for (i in px.indices) {
            rgb[i * 3] = (px[i] shr 16).toByte(); rgb[i * 3 + 1] = (px[i] shr 8).toByte(); rgb[i * 3 + 2] = px[i].toByte()
        }
        val out = FloatArray(n)
        if (lib.hie_crop_classify(h, rgb, bitmap.width, bitmap.height, out, n) < 0) fail("classify")
        return out.indices.sortedByDescending { out[it] }.take(top).map { (lib.hie_crop_label(h, it) ?: "?") to out[it] }
    }

    override fun close() = lib.hie_crop_close(h)
}

class SpeechToText(model: String, vocab: String, threads: Int = 2) : AutoCloseable {
    private val h = lib.hie_asr_open(model, vocab, threads) ?: fail("open ASR")

    /** 16 kHz mono 16-bit samples (what AudioRecord gives with ENCODING_PCM_16BIT). */
    fun transcribe(pcm: ShortArray): String {
        val buf = ByteArray(4096)
        val n = lib.hie_asr_transcribe(h, pcm, pcm.size, buf, buf.size)
        if (n < 0) fail("transcribe")
        return String(buf, 0, n, Charsets.UTF_8)
    }

    override fun close() = lib.hie_asr_close(h)
}

class TextToSpeech(dir: String, threads: Int = 2) : AutoCloseable {
    private val h = lib.hie_tts_open(dir, threads) ?: fail("open TTS")
    val sampleRate = lib.hie_tts_sample_rate()

    /** Mono 16-bit samples at [sampleRate]; play with AudioTrack. */
    fun speak(text: String, steps: Int = 3): ShortArray {
        val n = lib.hie_tts_synth(h, text, -1, steps, 1.0f, 0)
        if (n < 0) fail("synthesize")
        return lib.hie_tts_audio(h)?.getShortArray(0, n) ?: ShortArray(0)
    }

    override fun close() = lib.hie_tts_close(h)
}
