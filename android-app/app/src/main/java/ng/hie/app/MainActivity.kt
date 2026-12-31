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
    private val hausa get() = voicePrefs.getString("lang", "ha") == "ha"
    private fun tr(ha: String, en: String) = if (hausa) ha else en
    @Volatile private var partialBusy = false
    private var typed = ""
    @Volatile private var turn = 0
    private var player: AudioTrack? = null
    private var shot: Uri? = null
    private val scale get() = if (voicePrefs.getBoolean("big", false)) 1.35f else 1f
    @Volatile private var recording = false
    private val voicePrefs by lazy { getSharedPreferences("hie_voice_settings", MODE_PRIVATE) }
    @Volatile private var selectedHausaSpeaker: Int = 2

    private fun newId() = System.currentTimeMillis().toString()
    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()
    private fun ui(block: () -> Unit) = runOnUiThread(block)

    // ------------------------------------------------------------------ screen

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        shot = savedInstanceState?.getString("shot")?.let { Uri.parse(it) }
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
            text = tr("Ka turo hoton ganye ko ka yi tambaya game da amfanin gona.", "Send a leaf photo or ask about your crop.")
            setTextColor(muted); textSize = 16f; gravity = Gravity.CENTER
            setPadding(dp(40), 0, dp(40), 0)
        }
        val start = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; gravity = Gravity.CENTER }
        start.addView(empty)
        val examples = if (hausa) listOf("Ganyen masara na da tsutsa", "Ganyen tumatir na murɗewa", "Cutar rogo")
            else listOf("Worms on my maize leaves", "My tomato leaves are curling", "Cassava disease")
        for (q in examples) start.addView(TextView(this).apply {
            text = q; textSize = 15f * scale; setTextColor(ink); background = rounded(bubble, 16)
            setPadding(dp(14), dp(10), dp(14), dp(10))
            setOnClickListener { input.setText(q); send(null) }
        }, LinearLayout.LayoutParams(-2, -2).apply { topMargin = dp(10) })
        body.addView(list)
        body.addView(start, FrameLayout.LayoutParams(-1, -1))
        list.emptyView = start
        column.addView(body, LinearLayout.LayoutParams(-1, 0, 1f))

        val bar = LinearLayout(this).apply {
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(8), dp(8), dp(8), dp(8))
            background = rounded(field, 28)
        }
        bar.addView(circle("+", soft) { pickPhoto() })
        bar.addView(circle("📷", soft) { takePhoto() })
        top.addView(circle("■", field) { stopAll() })
        input = EditText(this).apply {
            hint = tr("Rubuta tambayarka", "Type your question")
            setHintTextColor(muted); setTextColor(ink); textSize = 15f
            background = null
            maxLines = 4
            setPadding(dp(10), 0, dp(10), 0)
        }
        bar.addView(input, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        micBtn = circle("🎤", soft) {}
        micBtn.setOnTouchListener { _, e ->
            when (e.action) {
                android.view.MotionEvent.ACTION_DOWN -> startRecording()
                android.view.MotionEvent.ACTION_UP, android.view.MotionEvent.ACTION_CANCEL -> recording = false
            }
            true
        }
        if (hausa) bar.addView(micBtn)   // speech recognition is Hausa only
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
            text = "English"; setTextColor(ink); isChecked = !hausa
            setOnCheckedChangeListener { _, on ->
                voicePrefs.edit().putString("lang", if (on) "en" else "ha").apply()
                recreate()
            }
        }, LinearLayout.LayoutParams(-1, dp(56)))
        panel.addView(Switch(this).apply {
            text = tr("Manyan rubutu", "Large text"); setTextColor(ink); isChecked = scale > 1f
            setOnCheckedChangeListener { _, on -> voicePrefs.edit().putBoolean("big", on).apply(); recreate() }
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
                deleted.add(c.id)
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
                text = m.text; textSize = 16f * scale; setTextColor(ink); setPadding(dp(8), dp(6), dp(8), dp(4))
            })
            wrap.addView(box)
        } else {
            wrap.addView(TextView(this).apply {
                text = m.text; textSize = 16f * scale; setTextColor(if (m.temp) muted else ink); setLineSpacing(0f, 1.2f)
            })
            if (hausa && m.speak.isNotEmpty()) wrap.addView(TextView(this).apply {
                text = "🔊"; textSize = 14f; setTextColor(Color.parseColor("#7fd49b"))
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

    private val deleted = mutableSetOf<String>()

    private fun addMsg(m: Msg, target: Chat? = null) = ui {
        val c = target ?: chat
        if (c.id in deleted) return@ui
        if (c.msgs.isEmpty() && m.fromUser) {
            c.title = m.text.take(28).ifEmpty { "Leaf photo, " + DateFormat.getDateInstance(DateFormat.MEDIUM).format(Date()) }
        }
        c.msgs.add(m)
        if (!m.temp) {
            c.stamp = System.currentTimeMillis()
            if (!chats.contains(c)) chats.add(c)
            save(c)
        }
        refresh()
    }

    private fun removeMsg(m: Msg, target: Chat? = null) = ui { (target ?: chat).msgs.remove(m); refresh() }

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
            val build = packageManager.getPackageInfo(packageName, 0).lastUpdateTime.toString()
            if (!marker.exists() || marker.readText() != build) {
                if ((assets.list("models") ?: emptyArray()).isEmpty()) {
                    addMsg(Msg(false, "The model files are missing from this build."))
                    return
                }
                val wait = Msg(false, "Preparing the models (first start only)…").apply { temp = true }
                addMsg(wait)
                root.deleteRecursively()
                copyAssets("models", root)
                marker.writeText(build)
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

    private fun takePhoto() {
        if (Build.VERSION.SDK_INT in 23..28 && checkSelfPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.WRITE_EXTERNAL_STORAGE), REQ_STORE)
            return
        }
        try {
            val values = android.content.ContentValues().apply {
                put(android.provider.MediaStore.Images.Media.DISPLAY_NAME, "leaf_${newId()}.jpg")
                put(android.provider.MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            }
            shot = contentResolver.insert(android.provider.MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            startActivityForResult(Intent(android.provider.MediaStore.ACTION_IMAGE_CAPTURE)
                .putExtra(android.provider.MediaStore.EXTRA_OUTPUT, shot), REQ_CAMERA)
        } catch (e: Exception) { addMsg(Msg(false, "Camera: ${e.message}")) }
    }

    override fun onSaveInstanceState(state: Bundle) {
        super.onSaveInstanceState(state)
        state.putString("shot", shot?.toString())
    }

    /** Drops the pending reply and silences speech. A model already running still finishes in the background. */
    private fun stopAll() {
        turn++
        chat.msgs.removeAll { it.temp }
        try { player?.stop() } catch (_: Exception) {}
        refresh()
    }

    private fun pickPhoto() {
        val pick = Intent(Intent.ACTION_GET_CONTENT).setType("image/*")
        startActivityForResult(Intent.createChooser(pick, "Leaf photo"), REQ_PHOTO)
    }

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        val uri = data?.data
        if (requestCode == REQ_PHOTO && resultCode == RESULT_OK && uri != null) send(uri)
        if (requestCode == REQ_CAMERA && resultCode == RESULT_OK) shot?.let { send(it) }
    }

    private fun decode(uri: Uri): Bitmap {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        var sample = 1
        while (max(bounds.outWidth, bounds.outHeight) / sample > 1000) sample *= 2
        val opts = BitmapFactory.Options().apply { inSampleSize = sample }
        val bmp = contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, opts) }
            ?: throw IllegalStateException("cannot read that photo")
        return upright(uri, bmp)
    }

    /** Camera photos are often stored sideways with an EXIF rotation tag. */
    private fun upright(uri: Uri, bmp: Bitmap): Bitmap {
        if (Build.VERSION.SDK_INT < 24) return bmp
        val tag = try {
            contentResolver.openInputStream(uri)?.use {
                android.media.ExifInterface(it).getAttributeInt(android.media.ExifInterface.TAG_ORIENTATION, 1)
            } ?: 1
        } catch (e: Exception) { 1 }
        val degrees = when (tag) { 3 -> 180f; 6 -> 90f; 8 -> 270f; else -> return bmp }
        val turn = android.graphics.Matrix().apply { postRotate(degrees) }
        return Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, turn, true)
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
        val target = chat
        val mine = turn
        work.execute {
            val wait = Msg(false, "…").apply { temp = true }
            try {
                val bmp = uri?.let { decode(it) }
                addMsg(Msg(true, text, "", bmp?.let { saveThumb(it) } ?: ""), target)
                addMsg(wait, target)
                val reply = if (bmp != null) answerPhoto(bmp) else answerText(text, target)
                removeMsg(wait, target)
                if (mine == turn) addMsg(reply, target)
            } catch (e: Throwable) {
                removeMsg(wait, target)
                addMsg(Msg(false, "Sorry, something went wrong: ${e.message}"), target)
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
            return say("Ban tabbata ba. Ka sake ɗaukar hoton ganye guda a cikin haske mai kyau.",
                "I am not sure. Take another photo of one leaf in good light.")
        }
        val label = lib.hie_crop_label(h, best) ?: ""
        val entry = advice.optJSONObject(label) ?: advice.optJSONObject("_fallback")
        val note = advice.optJSONObject("_disclaimer")
        val name = CropRag.retrieve(label.replace("__", " "), label, 1).firstOrNull()
        return say("${name?.titleHa ?: label}\n\n${entry?.optString("ha")}\n\n${note?.optString("ha")}",
            "${name?.titleEn ?: label}\n\n${entry?.optString("en")}\n\n${note?.optString("en")}")
    }

    /** Shows one language. The speaker button only ever reads Hausa. */
    private fun say(ha: String, en: String) = if (hausa) Msg(false, ha, ha) else Msg(false, en)

    /** Retrieval-grounded chat that remembers the last few turns. */
    private fun answerText(question: String, target: Chat): Msg {
        var past = emptyList<Msg>()
        val latch = java.util.concurrent.CountDownLatch(1)
        ui { past = target.msgs.filter { !it.temp }.dropLast(1).takeLast(4); latch.countDown() }
        latch.await()
        var hits = CropRag.retrieve(question, null, 2)
        // a follow-up such as "how do I stop it?" uses the earlier topic
        if (hits.isEmpty()) hits = past.asReversed().asSequence()
            .map { CropRag.retrieve(it.text.take(120), null, 2) }.firstOrNull { it.isNotEmpty() } ?: emptyList()
        if (hits.isEmpty()) return say("Sannu! Ka faɗa mini amfanin gona (ayaba, rogo, masara, shinkafa ko tumatir) da alamomin da ka gani.",
            "Hello! Tell me the crop (banana, cassava, maize, rice or tomato) and what you see.")
        val checked = say(hits[0].titleHa + "\n\n" + hits[0].textHa, hits[0].titleEn + "\n\n" + hits[0].textEn)
        val model = (if (prompts.optBoolean("use_model", true)) llm else null) ?: return checked
        return try {
            val history = past.joinToString("\n") { (if (it.fromUser) "Farmer: " else "HIE: ") + it.text.take(200) }
            val ask = "$history\nFarmer: $question\nReply only in ${if (hausa) "Hausa" else "English"}."
            val text = generate(model, ask, CropRag.context(hits))
            if (Safety.check(text, hits[0].label) != null) checked
            else {
                val note = advice.optJSONObject("_disclaimer")?.optString(if (hausa) "ha" else "en") ?: ""
                val full = "$text\n\n$note"
                say(full, full)
            }
        } catch (e: Throwable) { checked }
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

    private fun startRecording() {
        if (recording) return
        if (Build.VERSION.SDK_INT >= 23 && checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), REQ_MIC)
            return
        }
        recording = true
        typed = input.text.toString().trim()
        micBtn.text = "●"
        Thread {
            var rec: AudioRecord? = null
            try {
                val rate = 16000
                val minBuf = AudioRecord.getMinBufferSize(rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
                rec = AudioRecord(MediaRecorder.AudioSource.MIC, rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, max(minBuf, 32000))
                val all = ShortArray(rate * 30)
                var n = 0
                var shown = 0
                rec.startRecording()
                while (recording && n < all.size) {
                    val r = rec.read(all, n, min(1600, all.size - n))
                    if (r <= 0) break
                    n += r
                    // live text: re-read what has been said about every 1.5 s
                    if (n - shown >= rate * 3 / 2 && !partialBusy) {
                        shown = n; partialBusy = true
                        transcribe(all.copyOf(n))
                    }
                }
                if (n > rate / 2) transcribe(all.copyOf(n))
            } catch (e: Exception) {
                addMsg(Msg(false, "Mic: ${e.message}"))
            } finally {
                rec?.release(); recording = false
                ui { micBtn.text = "🎤" }
            }
        }.start()
    }

    private fun transcribe(pcm: ShortArray) = work.execute {
        try {
            val h = asr ?: throw IllegalStateException("speech recognition is not loaded")
            val buf = ByteArray(4096)
            val n = Hie.lib.hie_asr_transcribe(h, pcm, pcm.size, buf, buf.size)
            if (n < 0) throw IllegalStateException(Hie.error())
            val said = String(buf, 0, n, Charsets.UTF_8)
            ui { input.setText("$typed $said".trim()); input.setSelection(input.text.length) }
        } catch (e: Throwable) {
            addMsg(Msg(false, "${e.message}"))
        } finally { partialBusy = false }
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
        try { player?.stop() } catch (_: Exception) {}
        player = track
        track.write(samples, 0, samples.size)
        track.play()
        mainHandler.postDelayed({ track.release() }, samples.size * 1000L / rate + 1000)
    }

    companion object {
        private const val REQ_PHOTO = 1
        private const val REQ_MIC = 2
        private const val REQ_CAMERA = 3
        private const val REQ_STORE = 4
        private const val MIN_CONFIDENCE = 0.5f
        private val HAUSA_SPEAKER_IDS = intArrayOf(2, 15, 18)
    }
}
