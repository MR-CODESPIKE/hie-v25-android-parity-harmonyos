package ng.hie.app

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject

/** Tiny offline lexical retriever over the 17 supported crop classes. */
object CropRag {
    data class Hit(val label: String, val titleEn: String, val titleHa: String,
                   val textEn: String, val textHa: String, val score: Int)
    @Volatile private var docs: List<Hit> = emptyList()

    fun load(context: Context) {
        try {
            val root = JSONObject(context.assets.open("rag/crop_17.json").bufferedReader().use { it.readText() })
            val arr = root.optJSONArray("documents") ?: JSONArray()
            val loaded = mutableListOf<Hit>()
            for (i in 0 until arr.length()) {
                val d = arr.optJSONObject(i) ?: continue
                loaded.add(Hit(d.optString("label"), d.optString("title_en"), d.optString("title_ha"),
                    d.optString("text_en"), d.optString("text_ha"), 0))
            }
            docs = loaded
        } catch (_: Exception) { docs = emptyList() }
    }

    private fun terms(s: String): Set<String> = Regex("[\\p{L}\\p{N}]{2,}")
        .findAll(s.lowercase()).map { it.value }.filterNot { it in STOP }.toSet()

    fun retrieve(query: String, forcedLabel: String? = null, limit: Int = 3): List<Hit> {
        val q = terms(query)
        if (docs.isEmpty()) return emptyList()
        // A named crop limits the answer to that crop.
        val named = q.mapNotNull { CROPS[it] }.toSet()
        val wantsHealthy = "healthy" in q || "lafiya" in q
        return docs.filter { forcedLabel != null || named.isEmpty() || it.label.substringBefore("__") in named }.map { d ->
            val corpus = terms(d.label.replace("__", " ") + " " + d.titleEn + " " + d.titleHa + " " + d.textEn + " " + d.textHa)
            var score = q.count { it in corpus }
            if (forcedLabel != null && d.label == forcedLabel) score += 100
            // Boost exact class/crop mentions and preserve deterministic order.
            if (query.lowercase().contains(d.label.replace("__", " ").replace('_', ' '))) score += 12
            // "healthy" entries must not answer a question about a problem.
            if (forcedLabel == null && !wantsHealthy && d.label.endsWith("__healthy")) score /= 2
            if (d.label.endsWith("__care")) score = if (q.any { it in setOf("plant","planting","grow","growing","shuka","shukawa","dasa","noma") }) score + 5 else score / 3
            d.copy(score = score)
        }.filter { it.score >= 2 }.sortedByDescending { it.score }.take(limit)
    }

    fun context(hits: List<Hit>): String = hits.joinToString("\n\n") {
        "[${it.label}] ${it.titleEn} / ${it.titleHa}\nEnglish: ${it.textEn}\nHausa: ${it.textHa}"
    }

    fun fallback(hits: List<Hit>): String = hits.joinToString("\n\n") {
        "${it.titleHa}: ${it.textHa}\n${it.titleEn}: ${it.textEn}"
    }

    private val CROPS = mapOf("banana" to "banana", "ayaba" to "banana", "cassava" to "cassava", "rogo" to "cassava",
        "maize" to "maize", "corn" to "maize", "masara" to "maize", "rice" to "rice", "shinkafa" to "rice",
        "tomato" to "tomato", "tomatoes" to "tomato", "tumatir" to "tomato")

    private val STOP = setOf("the", "and", "for", "with", "from", "this", "that", "what", "how", "are", "is", "my", "in", "on", "to", "of", "a", "an", "i", "you", "it", "me", "na", "da", "ko", "ce", "shi", "wannan", "yadda", "don", "ake", "wani", "wata")
}
