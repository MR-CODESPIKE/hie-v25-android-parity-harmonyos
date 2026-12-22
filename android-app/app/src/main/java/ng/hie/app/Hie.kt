package ng.hie.app

import com.sun.jna.Library
import com.sun.jna.Native
import com.sun.jna.Pointer

/** The C interface of libhie.so (see include/hie.h). */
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
    /** text is UTF-8 bytes ending in a 0 byte */
    fun hie_tts_synth(h: Pointer, text: ByteArray, speaker: Int, steps: Int, speed: Float, seed: Int): Int
    fun hie_tts_audio(h: Pointer): Pointer?
    fun hie_tts_sample_rate(): Int

    fun hie_llm_open(model: String, tokenizer: String, threads: Int): Pointer?
    fun hie_llm_close(h: Pointer)
    /** system may be null; strings are UTF-8 bytes ending in a 0 byte */
    fun hie_llm_generate(h: Pointer, system: ByteArray?, user: ByteArray, maxNew: Int, out: ByteArray, cap: Int): Int
}

object Hie {
    val lib: HieC by lazy { Native.load("hie", HieC::class.java) }

    fun error(): String = lib.hie_last_error() ?: "unknown error"
}
