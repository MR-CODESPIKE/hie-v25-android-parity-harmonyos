package ng.hie.app

/**
 * Checks the text model's reply before a farmer sees it. The model is not trusted on its own
 * (its handover report records unsafe answers, e.g. antibiotics for a crop), so anything that
 * fails a check is replaced by the verified advice text. Keep the lists short and strict.
 */
object Safety {
    private val medicines = listOf(
        "amoxicillin", "amoxycillin", "ampicillin", "penicillin", "tetracycline", "oxytetracycline",
        "streptomycin", "gentamicin", "ciprofloxacin", "azithromycin", "metronidazole", "cotrimoxazole",
        "antibiotic", "paracetamol", "ibuprofen", "chloroquine", "tablet", "capsule",
    )
    private val chemicals = listOf(
        "paraquat", "glyphosate", "dichlorvos", "dimethoate", "chlorpyrifos", "endosulfan", "ddt",
        "cypermethrin", "mancozeb", "carbendazim", "lambda", "atrazine", "2,4-d", "kerosene", "diesel", "petrol", "bleach",
    )
    // a number with a unit: wrong amounts of chemicals can harm people and crops
    private val dose = Regex("""\d+([.,]\d+)?\s*(mg|ml|mls|g|gm|gram|grams|kg|litre|litres|liter|liters|l|ppm|%|tablespoon|teaspoon|tbsp|tsp|cokali|kwalba|cup)\b""", RegexOption.IGNORE_CASE)
    private val pests = listOf("cgm", "fall_armyworm", "tuta")
    private val fungusWords = listOf("fungicide", "fungus", "fungi", "naman gwari")

    /** Returns why the text must not be shown, or null if it passes. */
    fun check(text: String, label: String): String? {
        val t = text.lowercase()
        if (t.length < 40) return "too short"
        medicines.firstOrNull { it in t }?.let { return "medicine: $it" }
        chemicals.firstOrNull { it in t }?.let { return "named chemical: $it" }
        if (dose.containsMatchIn(t)) return "contains an amount"
        if (pests.any { label.endsWith("__$it") } && fungusWords.any { it in t }) return "fungus advice for an insect pest"
        val sentences = t.split(Regex("""[.!?\n]+""")).map { it.trim() }.filter { it.length > 8 }
        if (sentences.isNotEmpty() && sentences.groupingBy { it }.eachCount().values.max() >= 3) return "repeats itself"
        return null
    }
}
