package ng.hie.app

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.ArrayAdapter
import android.widget.BaseAdapter
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ListView
import android.widget.Switch
import android.widget.TextView
import com.sun.jna.Pointer
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.text.DateFormat
import java.util.Date
import java.util.concurrent.Executors
import kotlin.math.max
import kotlin.math.min

class Msg(val fromUser: Boolean, val text: String, val speak: String = "", val image: String = "") {
    var temp = false
}

class Chat(val id: String, var title: String, var stamp: Long = System.currentTimeMillis()) {
    val msgs = mutableListOf<Msg>()
}

class MainActivity : Activity() {
    private val work = Executors.newSingleThreadExecutor()
    private val threads = Runtime.getRuntime().availableProcessors().coerceIn(1, 4)
    private val mainHandler = Handler(Looper.getMainLooper())

    private val bg = Color.parseColor("#161616")
    private val panelBg = Color.parseColor("#1f1f1f")
    private val field = Color.parseColor("#262626")
    private val bubble = Color.parseColor("#2f2f2f")
    private val soft = Color.parseColor("#333333")
    private val muted = Color.parseColor("#b5b5b5")
    private val ink = Color.parseColor("#ececec")

    private lateinit var list: ListView
    private lateinit var input: EditText
    private lateinit var micBtn: TextView
    private lateinit var titleView: TextView
    private lateinit var drawer: FrameLayout
    private lateinit var history: ListView
    private lateinit var adapter: MsgAdapter
    private lateinit var voiceSettingsLabel: TextView

    private var crop: Pointer? = null
    private var asr: Pointer? = null
    private var tts: Pointer? = null
    private var llm: Pointer? = null
    private var prompts = JSONObject()
    private var advice = JSONObject()
    private val chats = mutableListOf<Chat>()
    private var chat = Chat(newId(), "New chat")
    private val chatsDir by lazy { File(filesDir, "chats").apply { mkdirs() } }
    @Volatile private var readAloud = false
    @Volatile private var recording = false
    private val voicePrefs by lazy { getSharedPreferences("hie_voice_settings", MODE_PRIVATE) }
    @Volatile private var selectedHausaSpeaker: Int = 2

    private fun newId() = System.currentTimeMillis().toString()
    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()
    private fun ui(block: () -> Unit) = runOnUiThread(block)

    // ------------------------------------------------------------------ screen

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        selectedHausaSpeaker = voicePrefs.getInt("hausa_speaker_id", 2).let { if (it in HAUSA_SPEAKER_IDS) it else 2 }
        val root = FrameLayout(this).apply { setBackgroundColor(bg) }
        val column = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }

        val top = LinearLayout(this).apply {
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(14), dp(12), dp(14), dp(8))
        }
        top.addView(circle("☰", field) { openDrawer() })
        titleView = TextView(this).apply {
            text = "Leaf check"; textSize = 17f; setTextColor(ink)
            setTypeface(typeface, android.graphics.Typeface.BOLD)
            setPadding(dp(12), 0, 0, 0)
        }
        top.addView(titleView, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        top.addView(circle("✎", field) { startNewChat() })
        column.addView(top)

        val body = FrameLayout(this)
        adapter = MsgAdapter()
        list = ListView(this).apply {
            divider = null
            dividerHeight = 0
            setPadding(dp(14), 0, dp(14), 0)
            clipToPadding = false
            this.adapter = this@MainActivity.adapter
        }
        val empty = TextView(this).apply {
            text = "Send a photo of a leaf and I will tell you what is wrong with the plant."
            setTextColor(muted); textSize = 16f; gravity = Gravity.CENTER
            setPadding(dp(40), 0, dp(40), 0)
        }
        body.addView(list)
        body.addView(empty, FrameLayout.LayoutParams(-1, -1))
        list.emptyView = empty
        column.addView(body, LinearLayout.LayoutParams(-1, 0, 1f))

        val bar = LinearLayout(this).apply {
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(8), dp(8), dp(8), dp(8))
            background = rounded(field, 28)
        }
        bar.addView(circle("+", soft) { pickPhoto() })
        input = EditText(this).apply {
            hint = "Send a leaf photo or ask a question"
            setHintTextColor(muted); setTextColor(ink); textSize = 15f
            background = null
            maxLines = 4
            setPadding(dp(10), 0, dp(10), 0)
        }
        bar.addView(input, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        micBtn = circle("Mic", soft) { toggleRecording() }.also { it.textSize = 12f }
        bar.addView(micBtn)
        val sendBtn = circle("↑", Color.parseColor("#f2f2f2")) { send(null) }
        sendBtn.setTextColor(bg)
        bar.addView(sendBtn)
        column.addView(bar, LinearLayout.LayoutParams(-1, -2).apply { setMargins(dp(14), 0, dp(14), dp(14)) })
        root.addView(column)

        drawer = buildDrawer()
        root.addView(drawer)
        setContentView(root)
        work.execute { setup() }
    }

    private fun rounded(color: Int, radius: Int) = GradientDrawable().apply {
        setColor(color); cornerRadius = dp(radius).toFloat()
    }

    private fun circle(label: String, color: Int, onClick: () -> Unit) = TextView(this).apply {
        text = label; textSize = 20f; setTextColor(ink); gravity = Gravity.CENTER
        background = GradientDrawable().apply { shape = GradientDrawable.OVAL; setColor(color) }
        layoutParams = LinearLayout.LayoutParams(dp(48), dp(48)).apply { setMargins(dp(2), 0, dp(2), 0) }
        isClickable = true
        setOnClickListener { onClick() }
    }

    private fun buildDrawer(): FrameLayout {
        val shade = FrameLayout(this).apply {
            setBackgroundColor(Color.parseColor("#8c000000")); visibility = View.GONE
            isClickable = true
            setOnClickListener { visibility = View.GONE }
        }
        val panel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL; setBackgroundColor(panelBg)
            setPadding(dp(14), dp(24), dp(14), dp(14)); isClickable = true
        }
        panel.addView(TextView(this).apply {
            text = "Chats"; textSize = 22f; setTextColor(ink)
            setTypeface(typeface, android.graphics.Typeface.BOLD); setPadding(dp(12), 0, 0, dp(12))
        })
        panel.addView(TextView(this).apply {
            text = "+  New chat"; textSize = 16f; setTextColor(ink); gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(14), 0, dp(14), 0); background = rounded(bubble, 12); isClickable = true
            setOnClickListener { startNewChat() }
        }, LinearLayout.LayoutParams(-1, dp(48)).apply { bottomMargin = dp(8) })
        history = ListView(this).apply {
            divider = null
            setOnItemClickListener { _, _, pos, _ -> openChat(sortedChats()[pos]) }
            setOnItemLongClickListener { _, _, pos, _ -> confirmDelete(sortedChats()[pos]); true }
        }
        panel.addView(history, LinearLayout.LayoutParams(-1, 0, 1f))
        panel.addView(Switch(this).apply {
            text = "Read replies aloud (Hausa)"; setTextColor(ink)
            setOnCheckedChangeListener { _, on -> readAloud = on }
        }, LinearLayout.LayoutParams(-1, dp(56)))
        voiceSettingsLabel = TextView(this).apply {
            textSize = 15f
            setTextColor(ink)
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(14), 0, dp(14), 0)
            background = rounded(bubble, 12)
            isClickable = true
            isFocusable = true
            setOnClickListener { showHausaVoicePicker() }
        }
        updateVoiceSettingsLabel()
        panel.addView(voiceSettingsLabel, LinearLayout.LayoutParams(-1, dp(52)).apply {
            topMargin = dp(6)
        })
        shade.addView(panel, FrameLayout.LayoutParams(dp(300), -1))
        return shade
    }

    private fun updateVoiceSettingsLabel() {
        if (::voiceSettingsLabel.isInitialized) {
            val number = HAUSA_SPEAKER_IDS.indexOf(selectedHausaSpeaker) + 1
            voiceSettingsLabel.text = "Hausa voice: Voice $number  ›"
        }
    }

    private fun showHausaVoicePicker() {
        val ids = HAUSA_SPEAKER_IDS
        val labels = arrayOf(
            "Voice 1 — Speaker 2",
            "Voice 2 — Speaker 15",
            "Voice 3 — Speaker 18"
        )
        var pending = ids.indexOf(selectedHausaSpeaker).coerceAtLeast(0)
        AlertDialog.Builder(this)
            .setTitle("Choose a Hausa voice")
            .setMessage("Select a voice, then save and hear a short preview.")
            .setSingleChoiceItems(labels, pending) { _, which -> pending = which }
            .setPositiveButton("Save & preview") { _, _ ->
                selectedHausaSpeaker = ids[pending]
                voicePrefs.edit().putInt("hausa_speaker_id", selectedHausaSpeaker).apply()
                updateVoiceSettingsLabel()
                speak("Sannu! Wannan gwajin muryar HIE ne. Za ka iya zaɓar muryar da ta fi maka daɗi.")
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun sortedChats() = chats.sortedByDescending { it.stamp }

    private fun openDrawer() {
        history.adapter = object : ArrayAdapter<String>(this, android.R.layout.simple_list_item_1, sortedChats().map { it.title }) {}
        drawer.visibility = View.VISIBLE
    }

    @Deprecated("Deprecated in Java")
    override fun onBackPressed() {
        if (drawer.visibility == View.VISIBLE) drawer.visibility = View.GONE else super.onBackPressed()
    }

    private fun confirmDelete(c: Chat) {
        AlertDialog.Builder(this).setTitle("Delete this chat?").setNegativeButton("Cancel", null)
            .setPositiveButton("Delete") { _, _ ->
                File(chatsDir, "${c.id}.json").delete()
                chats.remove(c)
                if (c === chat) startNewChat() else openDrawer()
            }.show()
    }

    private inner class MsgAdapter : BaseAdapter() {
        override fun getCount() = chat.msgs.size
        override fun getItem(position: Int) = chat.msgs[position]
        override fun getItemId(position: Int) = position.toLong()
        override fun getView(position: Int, convertView: View?, parent: ViewGroup?): View = row(chat.msgs[position])
    }

    private fun row(m: Msg): View {
        val wrap = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL; setPadding(0, dp(8), 0, dp(8))
            gravity = if (m.fromUser) Gravity.END else Gravity.START
        }
        if (m.fromUser) {
            val box = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL; background = rounded(bubble, 18); setPadding(dp(6), dp(6), dp(6), dp(6))
            }
            if (m.image.isNotEmpty()) box.addView(ImageView(this).apply {
                scaleType = ImageView.ScaleType.CENTER_CROP
                setImageBitmap(BitmapFactory.decodeFile(m.image))
            }, LinearLayout.LayoutParams(dp(200), dp(150)))
            if (m.text.isNotEmpty()) box.addView(TextView(this).apply {
                text = m.text; textSize = 16f; setTextColor(ink); setPadding(dp(8), dp(6), dp(8), dp(4))
            })
            wrap.addView(box)
        } else {
            wrap.addView(TextView(this).apply {
                text = m.text; textSize = 16f; setTextColor(if (m.temp) muted else ink); setLineSpacing(0f, 1.2f)
            })
            if (m.speak.isNotEmpty()) wrap.addView(TextView(this).apply {
                text = "▶  Listen"; textSize = 14f; setTextColor(Color.parseColor("#7fd49b"))
                setPadding(0, dp(10), dp(16), dp(6)); isClickable = true
                setOnClickListener { speak(m.speak) }
            })
        }
        return wrap
    }

    private fun refresh() {
        adapter.notifyDataSetChanged()
        list.post { list.setSelection(max(0, adapter.count - 1)) }
        titleView.text = if (chat.msgs.isEmpty()) "Leaf check" else chat.title
    }

    // ------------------------------------------------------------------ chats on disk

    private fun save(c: Chat) {
        val arr = JSONArray()
        c.msgs.filter { !it.temp }.forEach {
            arr.put(JSONObject().put("u", it.fromUser).put("t", it.text).put("s", it.speak).put("i", it.image))
        }
        File(chatsDir, "${c.id}.json").writeText(JSONObject().put("title", c.title).put("stamp", c.stamp).put("msgs", arr).toString())
    }

    private fun loadChats() {
        chats.clear()
        chatsDir.listFiles { f -> f.name.endsWith(".json") }?.forEach { f ->
            try {
                val o = JSONObject(f.readText())
                val c = Chat(f.nameWithoutExtension, o.optString("title", "Chat"), o.optLong("stamp"))
                val arr = o.getJSONArray("msgs")
                for (i in 0 until arr.length()) {
                    val m = arr.getJSONObject(i)
                    c.msgs.add(Msg(m.getBoolean("u"), m.getString("t"), m.optString("s"), m.optString("i")))
                }
                chats.add(c)
            } catch (e: Exception) { /* skip a damaged file */ }
        }
    }

    private fun openChat(c: Chat) { chat = c; drawer.visibility = View.GONE; refresh() }

    private fun startNewChat() {
        chat = Chat(newId(), "New chat"); drawer.visibility = View.GONE; refresh()
    }

    private fun addMsg(m: Msg) = ui {
        if (chat.msgs.isEmpty() && m.fromUser) {
            chat.title = m.text.take(28).ifEmpty { "Leaf photo, " + DateFormat.getDateInstance(DateFormat.MEDIUM).format(Date()) }
        }
        chat.msgs.add(m)
        if (!m.temp) {
            chat.stamp = System.currentTimeMillis()
            if (!chats.contains(chat)) chats.add(chat)
            save(chat)
        }
        refresh()
    }

    private fun removeMsg(m: Msg) = ui { chat.msgs.remove(m); refresh() }

    // ------------------------------------------------------------------ models

    private fun copyAssets(path: String, dest: File) {
        val names = assets.list(path) ?: return
        if (names.isEmpty()) {
            dest.parentFile?.mkdirs()
            assets.open(path).use { input -> dest.outputStream().use { input.copyTo(it, 1 shl 20) } }
        } else {
            dest.mkdirs()
            for (n in names) copyAssets("$path/$n", File(dest, n))
        }
    }

    private fun setup() {
        try {
            val root = File(filesDir, "models")
            val marker = File(filesDir, "models.ok")
            if (!marker.exists()) {
                if ((assets.list("models") ?: emptyArray()).isEmpty()) {
                    addMsg(Msg(false, "The model files are missing from this build."))
                    return
                }
                val wait = Msg(false, "Preparing the models (first start only)…").apply { temp = true }
                addMsg(wait)
                root.deleteRecursively()
                copyAssets("models", root)
                marker.writeText("ok")
                removeMsg(wait)
            }
            val lib = Hie.lib
            crop = lib.hie_crop_open(File(root, "crop.hie").path, threads)
            asr = lib.hie_asr_open(File(root, "asr.hpk").path, File(root, "asr_vocab.txt").path, threads)
            tts = lib.hie_tts_open(File(root, "tts").path, threads)
            if (File(root, "llm.hpk").exists()) {
                llm = lib.hie_llm_open(File(root, "llm.hpk").path, File(root, "llm_tok.txt").path, threads)
            }
            try {
                prompts = JSONObject(assets.open("prompt.json").bufferedReader().use { it.readText() })
            } catch (e: Exception) { prompts = JSONObject() }
            try {
                advice = JSONObject(assets.open("advice.json").bufferedReader().use { it.readText() })
            } catch (e: Exception) { advice = JSONObject() }
            CropRag.load(this)
            loadChats()
            val missing = listOf("crop" to crop, "speech recognition" to asr, "speech synthesis" to tts).filter { it.second == null }
            if (missing.isNotEmpty()) addMsg(Msg(false, "Not loaded: ${missing.map { it.first }}. ${Hie.error()}"))
            ui { chats.maxByOrNull { it.stamp }?.let { chat = it }; refresh() }
        } catch (e: Throwable) {
            addMsg(Msg(false, "Start-up failed: ${e.message}"))
        }
    }

    // ------------------------------------------------------------------ sending

    private fun pickPhoto() {
        val pick = Intent(Intent.ACTION_GET_CONTENT).setType("image/*")
        startActivityForResult(Intent.createChooser(pick, "Leaf photo"), REQ_PHOTO)
    }

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        val uri = data?.data
        if (requestCode == REQ_PHOTO && resultCode == RESULT_OK && uri != null) send(uri)
    }

    private fun decode(uri: Uri): Bitmap {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        var sample = 1
        while (max(bounds.outWidth, bounds.outHeight) / sample > 1000) sample *= 2
        val opts = BitmapFactory.Options().apply { inSampleSize = sample }
        return contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, opts) }
            ?: throw IllegalStateException("cannot read that photo")
    }

    private fun saveThumb(bmp: Bitmap): String {
        val f = max(bmp.width, bmp.height) / 480f
        val small = if (f > 1f) Bitmap.createScaledBitmap(bmp, (bmp.width / f).toInt(), (bmp.height / f).toInt(), true) else bmp
        val file = File(chatsDir, "${chat.id}_${System.currentTimeMillis()}.jpg")
        FileOutputStream(file).use { small.compress(Bitmap.CompressFormat.JPEG, 85, it) }
        return file.path
    }

    private fun send(uri: Uri?) {
        val text = input.text.toString().trim()
        if (text.isEmpty() && uri == null) return
        input.setText("")
        work.execute {
            val wait = Msg(false, "…").apply { temp = true }
            try {
                val bmp = uri?.let { decode(it) }
                addMsg(Msg(true, text, "", bmp?.let { saveThumb(it) } ?: ""))
                addMsg(wait)
                val reply = if (bmp != null) answerPhoto(bmp) else answerText(text)
                removeMsg(wait)
                addMsg(reply)
                if (readAloud && reply.speak.isNotEmpty()) speakNow(reply.speak)
            } catch (e: Throwable) {
                removeMsg(wait)
                addMsg(Msg(false, "Sorry, something went wrong: ${e.message}"))
            }
        }
    }

    private fun pretty(label: String) = label.replace("__", " – ").replace("_", " ")

    /** Photo -> disease name -> explanation. The explanation comes from advice.json for now; the text model plugs in here. */
    private fun answerPhoto(bmp: Bitmap): Msg {
        val h = crop ?: return Msg(false, "The crop model is not loaded.")
        val small = Bitmap.createScaledBitmap(bmp, 224, 224, true)
        val px = IntArray(224 * 224)
        small.getPixels(px, 0, 224, 0, 0, 224, 224)
        val rgb = ByteArray(224 * 224 * 3)
        for (i in px.indices) {
            rgb[i * 3] = (px[i] shr 16).toByte(); rgb[i * 3 + 1] = (px[i] shr 8).toByte(); rgb[i * 3 + 2] = px[i].toByte()
        }
        val lib = Hie.lib
        val n = lib.hie_crop_class_count(h)
        val out = FloatArray(n)
        if (lib.hie_crop_classify(h, rgb, 224, 224, out, n) < 0) throw IllegalStateException(Hie.error())
        val best = out.indices.maxByOrNull { out[it] } ?: 0
        if (out[best] < MIN_CONFIDENCE) {
            return Msg(false, "I am not sure about this photo. Please take another one in good light, with one leaf filling the picture.")
        }
        val label = lib.hie_crop_label(h, best) ?: ""
        val entry = advice.optJSONObject(label)
        val ha = entry?.optString("ha", "") ?: ""
        val en = entry?.optString("en", "") ?: ""
        val verified: Msg? = when {
            ha.isNotEmpty() && en.isNotEmpty() -> Msg(false, "$ha\n\n$en", ha)
            ha.isNotEmpty() -> Msg(false, ha, ha)
            en.isNotEmpty() -> Msg(false, en)
            else -> null
        }
        if (label.endsWith("__healthy")) {
            return verified ?: Msg(false, "This leaf looks healthy. Keep checking your plants regularly.")
        }
        val fallback = verified ?: fallbackMsg(label)
        val hits = CropRag.retrieve(label.replace("__", " "), label, 1)
        val context = CropRag.context(hits)
        val model = (if (prompts.optBoolean("use_model", true)) llm else null) ?: return fallback
        return try {
            val generated = generate(model, "Explain the likely finding for $label in simple English and Hausa. Give cautious next steps.", context)
            if (Safety.check(generated, label) == null) withDisclaimer(generated) else fallback
        } catch (e: Throwable) { fallback }
    }

    /** Text-only questions retrieve the closest of the 17 crop topics before generation. */
    private fun answerText(question: String): Msg {
        val hits = CropRag.retrieve(question, null, 3)
        if (hits.isEmpty()) return Msg(false, "I can currently answer questions related to the 17 supported banana, cassava, maize, rice and tomato leaf classes. Please mention the crop or describe the leaf symptoms.\n\nA halin yanzu zan iya amsa tambayoyi kan rukunan ganyen ayaba, rogo, masara, shinkafa da tumatir guda 17. Ka faɗi amfanin gonar ko alamomin ganyen.")
        val context = CropRag.context(hits)
        val model = (if (prompts.optBoolean("use_model", true)) llm else null)
        if (model == null) return Msg(false, CropRag.fallback(hits))
        return try {
            val generated = generate(model, question, context)
            if (Safety.check(generated, "") == null) withDisclaimer(generated)
            else Msg(false, CropRag.fallback(hits))
        } catch (_: Throwable) { Msg(false, CropRag.fallback(hits)) }
    }

    private fun fallbackMsg(label: String): Msg {
        val f = advice.optJSONObject("_fallback")
        val ha = f?.optString("ha", "") ?: ""
        val en = f?.optString("en", "")?.ifEmpty { null } ?: "Please ask your local agricultural extension officer for advice."
        val base = "This looks like ${pretty(label)}. $en"
        return if (ha.isNotEmpty()) Msg(false, "$ha\n\n$base", ha) else Msg(false, base)
    }

    private fun withDisclaimer(text: String): Msg {
        val d = advice.optJSONObject("_disclaimer")
        val dHa = d?.optString("ha", "") ?: ""
        val dEn = d?.optString("en", "")?.ifEmpty { null } ?: "Check with an agricultural extension officer before treating your crop."
        val shown = text + "\n\n" + (if (dHa.isNotEmpty()) "$dHa\n" else "") + dEn
        // speak the start of the reply only: synthesis time grows with the length of the text
        var spoken = text
        if (spoken.length > 300) {
            val cut = spoken.lastIndexOf('.', 300)
            spoken = if (cut > 60) spoken.substring(0, cut + 1) else spoken.substring(0, 300)
        }
        return Msg(false, shown, if (dHa.isNotEmpty()) "$spoken $dHa" else spoken)
    }

    /** Ground the text model in retrieved bilingual crop knowledge. */
    private fun generate(model: Pointer, question: String, context: String): String {
        val system = prompts.optString("system", "").ifEmpty { null }
        val template = prompts.optString("user", "Question: %QUESTION%\n\nRetrieved crop knowledge:\n%CONTEXT%")
        val user = template.replace("%QUESTION%", question).replace("%CONTEXT%", context)
        val buf = ByteArray(8192)
        val n = Hie.lib.hie_llm_generate(model, system?.toByteArray(Charsets.UTF_8)?.plus(0), user.toByteArray(Charsets.UTF_8) + 0,
            prompts.optInt("max_new_tokens", 220), buf, buf.size)
        if (n < 0) throw IllegalStateException(Hie.error())
        return String(buf, 0, n, Charsets.UTF_8)
    }

    // ------------------------------------------------------------------ voice

    private fun toggleRecording() {
        if (recording) { recording = false; return }
        if (Build.VERSION.SDK_INT >= 23 && checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), REQ_MIC)
            return
        }
        recording = true
        micBtn.text = "Stop"
        Thread {
            val rate = 16000
            val minBuf = AudioRecord.getMinBufferSize(rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
            val rec = AudioRecord(MediaRecorder.AudioSource.MIC, rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, max(minBuf, 32000))
            val all = ShortArray(rate * 30)
            val buf = ShortArray(4096)
            var n = 0
            rec.startRecording()
            while (recording && n < all.size) {
                val r = rec.read(buf, 0, min(buf.size, all.size - n))
                if (r <= 0) break
                System.arraycopy(buf, 0, all, n, r)
                n += r
            }
            rec.stop(); rec.release(); recording = false
            ui { micBtn.text = "Mic" }
            transcribe(all.copyOf(n))
        }.start()
    }

    @Deprecated("Deprecated in Java")
    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQ_MIC && grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) toggleRecording()
    }

    private fun transcribe(pcm: ShortArray) = work.execute {
        try {
            val h = asr ?: throw IllegalStateException("speech recognition is not loaded")
            val buf = ByteArray(4096)
            val n = Hie.lib.hie_asr_transcribe(h, pcm, pcm.size, buf, buf.size)
            if (n < 0) throw IllegalStateException(Hie.error())
            val said = String(buf, 0, n, Charsets.UTF_8)
            ui { input.setText(said); input.setSelection(said.length) }
        } catch (e: Throwable) {
            addMsg(Msg(false, "Sorry, I could not understand the recording: ${e.message}"))
        }
    }

    private fun speak(text: String) = work.execute {
        try { speakNow(text) } catch (e: Throwable) { addMsg(Msg(false, "Sorry, I could not play the audio: ${e.message}")) }
    }

    private fun speakNow(text: String) {
        val h = tts ?: throw IllegalStateException("speech synthesis is not loaded")
        val lib = Hie.lib
        val n = lib.hie_tts_synth(h, text.toByteArray(Charsets.UTF_8) + 0, selectedHausaSpeaker, 3, 1.0f, 0)
        if (n < 0) throw IllegalStateException(Hie.error())
        val samples = lib.hie_tts_audio(h)?.getShortArray(0, n) ?: throw IllegalStateException("no audio")
        val rate = lib.hie_tts_sample_rate()
        @Suppress("DEPRECATION")
        val track = AudioTrack(AudioManager.STREAM_MUSIC, rate, AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_16BIT, samples.size * 2, AudioTrack.MODE_STATIC)
        track.write(samples, 0, samples.size)
        track.play()
        mainHandler.postDelayed({ track.release() }, samples.size * 1000L / rate + 1000)
    }

    companion object {
        private const val REQ_PHOTO = 1
        private const val REQ_MIC = 2
        private const val MIN_CONFIDENCE = 0.5f
        private val HAUSA_SPEAKER_IDS = intArrayOf(2, 15, 18)
    }
}
