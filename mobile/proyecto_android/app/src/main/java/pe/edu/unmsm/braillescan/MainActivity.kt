package pe.edu.unmsm.braillescan

import android.app.Activity
import android.app.AlertDialog
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.ImageDecoder
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.text.SpannableString
import android.text.Spanned
import android.text.style.BackgroundColorSpan
import android.net.Uri
import android.os.Bundle
import android.provider.MediaStore
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.text.InputType
import android.view.View
import android.view.WindowInsets
import android.widget.*
import androidx.core.content.FileProvider
import java.io.File
import java.nio.ByteBuffer
import java.util.Locale
import java.util.concurrent.Executors

class MainActivity : Activity() {
    private val bg = Color.rgb(240,245,248)
    private val ink = Color.rgb(18,42,58)
    private val teal = Color.rgb(0,110,108)
    private val muted = Color.rgb(69,91,105)
    private val executor = Executors.newSingleThreadExecutor()
    private lateinit var root: LinearLayout
    private lateinit var status: TextView
    private lateinit var sourceLabel: TextView
    private lateinit var exampleButton: Button
    private lateinit var camera: Button
    private lateinit var gallery: Button
    private lateinit var imageType: Button
    private lateinit var imageTypeHint: TextView
    private lateinit var reviewNote: TextView
    private var selectedProfile = "physical"
    private lateinit var confirmed: CheckBox
    private lateinit var recognize: Button
    private lateinit var clear: Button
    private lateinit var original: ImageView
    private lateinit var annotated: ImageView
    private lateinit var stats: TextView
    private lateinit var braille: TextView
    private lateinit var transcript: TextView
    private lateinit var textCount: TextView
    private lateinit var edit: Button
    private lateinit var copy: Button
    private lateinit var extra: LinearLayout
    private lateinit var toggleExtra: Button
    private lateinit var scroll: ScrollView
    private lateinit var outputPanel: LinearLayout
    private lateinit var retry: Button
    private lateinit var details: TextView
    private lateinit var speak: Button
    private lateinit var stop: Button
    private lateinit var save: Button
    private lateinit var voiceStatus: TextView
    private lateinit var progress: ProgressBar
    private val profileKeys = arrayOf("physical", "crop", "synthetic")
    private val profileLabels = arrayOf("Documento completo", "Texto corto o recorte", "Imagen generada por computadora")
    private var engine: OfflineEngine? = null
    private var examples = emptyList<Example>()
    private var selectedExample: Example? = null
    private var imageBytes: ByteArray? = null
    private var captureFile: File? = null
    private var pendingText: String? = null
    private var busy = false
    @Volatile private var destroyed = false
    private var tts: TextToSpeech? = null
    private var voiceReady = false
    private var recognizedText = ""
    private var reading = false
    private var speechGeneration = 0L
    private var speechParts = emptyList<String>()
    private var speechIndex = 0

    private fun dp(v: Int) = (v * resources.displayMetrics.density + .5f).toInt()
    private fun rounded(color: Int, radius: Int = 14): GradientDrawable =
        GradientDrawable().apply { setColor(color); cornerRadius = dp(radius).toFloat() }
    private fun column(): LinearLayout = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
    private fun LinearLayout.add(v: View, gap: Int = 8) {
        v.isSaveEnabled = false
        addView(v, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(gap) })
    }
    private fun text(value: String, size: Float = 16f, color: Int = ink, bold: Boolean = false) =
        TextView(this).apply {
            text = value; textSize = size; setTextColor(color); setLineSpacing(dp(3).toFloat(), 1f)
            if (bold) setTypeface(null, Typeface.BOLD)
        }
    private fun button(label: String, main: Boolean = false, action: () -> Unit) =
        Button(this).apply {
            text = label; isAllCaps = false; textSize = 16f; minHeight = dp(52)
            setTextColor(ColorStateList(arrayOf(intArrayOf(-android.R.attr.state_enabled), intArrayOf()), intArrayOf(Color.rgb(125,139,145), if (main) Color.WHITE else ink)))
            val surface = ColorStateList(arrayOf(intArrayOf(-android.R.attr.state_enabled), intArrayOf()), intArrayOf(Color.rgb(229,235,238), if (main) teal else Color.rgb(226,239,239)))
            val shape = rounded(Color.WHITE, 16).apply { setColor(surface) }
            background = RippleDrawable(ColorStateList.valueOf(Color.rgb(176,214,210)), shape, null)
            setPadding(dp(14), dp(12), dp(14), dp(12))
            stateListAnimator = null
            setOnClickListener { action() }
        }
    private fun section(title: String): LinearLayout {
        val panel = column().apply {
            background = rounded(Color.WHITE, 24)
            elevation = dp(2).toFloat()
            setPadding(dp(18), dp(18), dp(18), dp(18))
        }
        panel.add(text(title, 20f, ink, true), 0)
        root.add(panel, 16)
        return panel
    }
    private fun preview(label: String): ImageView = ImageView(this).apply {
        contentDescription = label; adjustViewBounds = true
        scaleType = ImageView.ScaleType.FIT_CENTER
        maxHeight = dp(400)
        visibility = View.GONE
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // No images or text are persisted in UI state.
        captureFile = savedInstanceState?.getString("cameraPath")?.let { path ->
            File(path).takeIf { it.parentFile == File(cacheDir, "capture") && it.name.startsWith("capture_") }
        }
        File(cacheDir, "capture").listFiles()?.filter { it != captureFile }?.forEach { it.delete() }

        scroll = ScrollView(this).apply { isFillViewport = true; setBackgroundColor(bg) }
        root = column().apply { isFocusableInTouchMode = true; setPadding(dp(18), dp(14), dp(18), dp(24)); isSaveFromParentEnabled = false }
        scroll.addView(root)
        setContentView(scroll)
        scroll.setOnApplyWindowInsetsListener { v, insets ->
            if (android.os.Build.VERSION.SDK_INT >= 30) {
                val bars = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
                v.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            } else {
                @Suppress("DEPRECATION")
                v.setPadding(insets.systemWindowInsetLeft, insets.systemWindowInsetTop,
                    insets.systemWindowInsetRight, insets.systemWindowInsetBottom)
            }
            insets
        }
        scroll.requestApplyInsets()
        val hero = column().apply {
            background = GradientDrawable(GradientDrawable.Orientation.TL_BR,
                intArrayOf(Color.rgb(17,45,65), Color.rgb(0,103,105))).apply { cornerRadius = dp(26).toFloat() }
            setPadding(dp(22), dp(24), dp(22), dp(24))
        }
        hero.add(text("BRAILLESCAN-R", 13f, Color.rgb(155,229,216), true), 0)
        hero.add(text("Lee el braille", 31f, Color.WHITE, true), 6)
        hero.add(text("Convierte una imagen en texto y escúchala en español.", 17f, Color.rgb(235,246,247)), 6)
        hero.add(text("●  Sin conexión  ·  Procesamiento privado", 13f, Color.rgb(181,236,224)), 14)
        root.add(hero, 0)
        val input = section("1. Elige una imagen")
        input.add(text("Fotografía una página bien iluminada, o selecciona una imagen.", 14f, muted), 4)
        camera = button("Tomar foto", true) { takePhoto() }
        gallery = button("Abrir galería") { chooseGallery() }
        exampleButton = button("Probar un ejemplo") { chooseExample() }
        input.add(camera); input.add(gallery); input.add(exampleButton, 6)
        sourceLabel = text("Ninguna imagen seleccionada", 14f, muted)
        input.add(sourceLabel)
        original = preview("Imagen seleccionada")
        input.add(original)
        imageType = button("Documento completo") { chooseImageType() }
        imageType.visibility = View.GONE
        input.add(imageType)
        imageTypeHint = text("", 14f, muted)
        imageTypeHint.visibility = View.GONE
        input.add(imageTypeHint)
        confirmed = CheckBox(this).apply {
            text = "Esta imagen es para una prueba, no una evaluación reservada."
            setTextColor(ink); textSize = 14f
            visibility = View.GONE
            setOnCheckedChangeListener { _, _ -> refresh() }
        }
        input.add(confirmed)
        recognize = button("Reconocer braille", true) { runRecognition() }
        clear = button("Nueva imagen") { clearSelection(); message("Selecciona una imagen."); refresh() }
        input.add(recognize)
        status = text("Preparando lector…", 15f, muted).apply {
            accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE
        }
        input.add(status)
        progress = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            visibility = View.GONE; isIndeterminate = true; max = 100
            progressTintList = ColorStateList.valueOf(teal)
        }
        input.add(progress)
        retry = button("Reintentar") { initEngine() }
        retry.visibility = View.GONE
        input.add(retry)
        input.add(clear)

        outputPanel = section("2. Tu lectura")
        textCount = text("El resultado aparecerá aquí.", 14f, muted)
        outputPanel.add(textCount)
        reviewNote = text("", 14f, Color.rgb(112,72,19)).apply {
            background = rounded(Color.rgb(255,243,220), 12)
            setPadding(dp(12),dp(10),dp(12),dp(10))
            visibility = View.GONE
        }
        outputPanel.add(reviewNote)
        speak = button("Escuchar texto completo", true) { speakText() }
        stop = button("Detener lectura") { stopSpeech("Lectura detenida.") }
        edit = button("Editar texto") { editText() }
        copy = button("Copiar texto") {
            (getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager)
                .setPrimaryClip(ClipData.newPlainText("BrailleScan-R", recognizedText))
            Toast.makeText(this, "Texto completo copiado.", Toast.LENGTH_SHORT).show()
        }
        save = button("Guardar texto (.txt)") { saveText() }
        outputPanel.add(speak); outputPanel.add(stop)
        voiceStatus = text("Preparando voz…", 14f, muted).apply {
            accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE
        }
        outputPanel.add(voiceStatus)
        val actions = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        actions.addView(edit, LinearLayout.LayoutParams(0, -2, 1f).apply { marginEnd = dp(4) })
        actions.addView(copy, LinearLayout.LayoutParams(0, -2, 1f).apply { marginStart = dp(4) })
        outputPanel.add(actions); outputPanel.add(save)
        // The page itself scrolls; there is no nested, height-limited text editor.
        transcript = text("", 19f).apply {
            id = View.generateViewId()
            setTextIsSelectable(true)
            setSingleLine(false)
            setHorizontallyScrolling(false)
            maxLines = Int.MAX_VALUE
            ellipsize = null
            setPadding(dp(16), dp(16), dp(16), dp(16))
            background = rounded(bg)
            gravity = android.view.Gravity.TOP or android.view.Gravity.START
            hint = "Todavía no hay texto reconocido."
            setHintTextColor(muted)
            minHeight = dp(100)
        }
        toggleExtra = button("Ver detecciones y braille") {
            val open = extra.visibility != View.VISIBLE
            extra.visibility = if (open) View.VISIBLE else View.GONE
            toggleExtra.text = if (open) "Ocultar detalles" else "Ver detecciones y braille"
        }
        outputPanel.add(toggleExtra, 12)
        extra = column().apply { visibility = View.GONE }
        outputPanel.add(extra)
        outputPanel.add(transcript)
        stats = text("Sin resultados", 15f, muted)
        extra.add(stats)
        annotated = preview("Imagen con las celdas braille detectadas")
        extra.add(annotated)
        extra.add(text("Braille reconocido", 15f, ink, true))
        braille = text("", 22f).apply { setTextIsSelectable(true); maxLines = Int.MAX_VALUE }
        extra.add(braille)
        details = text("", 14f, muted)
        extra.add(details)
        outputPanel.add(button("Volver al inicio") { scroll.smoothScrollTo(0, 0) }, 12)
        root.add(text("Revisa siempre la lectura. Puede haber errores, especialmente en fotografías. No utilices el resultado para documentos importantes.", 13f, muted), 16)
        root.requestFocus()
        initVoice()
        refresh()
        initEngine()
    }

    private fun message(value: String) { status.text = value }
    private fun refresh() {
        if (!::recognize.isInitialized || !::details.isInitialized) return
        val connected = engine != null
        exampleButton.isEnabled = !busy && connected && examples.isNotEmpty()
        camera.isEnabled = !busy && connected; gallery.isEnabled = !busy && connected
        imageType.isEnabled = !busy && selectedExample == null; confirmed.isEnabled = !busy
        clear.isEnabled = !busy
        recognize.isEnabled = !busy && connected &&
            (selectedExample != null || (imageBytes != null && confirmed.isChecked))
        val hasText = recognizedText.isNotBlank()
        speak.isEnabled = !busy && voiceReady && hasText && !reading
        stop.isEnabled = reading
        stop.visibility = if (reading) View.VISIBLE else View.GONE
        edit.isEnabled = !busy && hasText
        copy.isEnabled = !busy && hasText
        save.isEnabled = !busy && hasText
        toggleExtra.isEnabled = !busy && annotated.visibility == View.VISIBLE
        retry.visibility = if (!busy && !connected) View.VISIBLE else View.GONE
        progress.visibility = if (busy) View.VISIBLE else View.GONE
    }
    private fun clearResults() {
        stopSpeech(if (voiceReady) "Voz disponible sin conexión." else null)
        annotated.setImageDrawable(null); annotated.visibility = View.GONE
        stats.text = "Sin resultados"; braille.text = ""
        setRecognizedText("")
        details.text = ""
        extra.visibility = View.GONE
        toggleExtra.text = "Ver detecciones y braille"
        refresh()
    }
    private fun clearSelection() {
        selectedExample = null; imageBytes = null
        selectedProfile = "physical"
        imageType.visibility = View.GONE; imageTypeHint.visibility = View.GONE
        original.setImageDrawable(null); original.visibility = View.GONE
        confirmed.isChecked = false; confirmed.visibility = View.GONE
        sourceLabel.text = "Ninguna imagen seleccionada"
        clearResults()
    }
    private fun <T> task(label: String, work: () -> T, done: (T) -> Unit) {
        if (busy) return
        busy = true; progress.isIndeterminate = true; message(label); refresh()
        executor.execute {
            try {
                val result = work()
                runOnUiThread {
                    if (isFinishing || isDestroyed) return@runOnUiThread
                    try { done(result) } catch (_: Exception) { message("No se pudo mostrar el resultado.") }
                    finally { busy = false; refresh() }
                }
            } catch (e: Throwable) {
                android.util.Log.e("BrailleScan", "Operation failed", e)
                val msg = if (e is OfflineError || e is IllegalStateException) e.message ?: "Error" else if(e is ai.onnxruntime.OrtException) "No se pudo leer la imagen. Prueba otra imagen o vuelve a abrir la aplicación." else if(e is OutOfMemoryError) "Memoria insuficiente. Usa una imagen de menor resolución." else
                    "No se completó la operación. Revisa el formato, espacio, memoria y modelos incluidos."
                runOnUiThread {
                    if (isFinishing || isDestroyed) return@runOnUiThread
                    busy = false; message(msg); refresh()
                }
            }
        }
    }
    private fun initEngine() {
        if (busy) return
        clearSelection()
        task("Preparando lector sin conexión…", {
            engine?.close()
            engine = null
            OfflineEngine(applicationContext)
        }) {
            engine = it; examples = it.examples
            message("Listo para leer una imagen.")
        }
    }
    private fun bitmap(bytes: ByteArray): Bitmap {
        return ImageDecoder.decodeBitmap(ImageDecoder.createSource(ByteBuffer.wrap(bytes))) { decoder, info, _ ->
            val w = info.size.width; val h = info.size.height
            if (w.toLong() * h.toLong() > 16_000_000L) throw OfflineError("Máximo 16 megapíxeles. Ajusta la resolución de la cámara o elige otra imagen.")
            val ratio = minOf(1.0, 1400.0 / maxOf(w, h))
            decoder.setTargetSize(maxOf(1, (w * ratio).toInt()), maxOf(1, (h * ratio).toInt()))
            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
        }
    }
    private fun chooseExample() {
        val client = engine ?: return
        val list = examples
        AlertDialog.Builder(this).setTitle("Elige un ejemplo").setItems(list.mapIndexed { index, item -> "Ejemplo ${index + 1} · " + if (item.profile == "synthetic") "Página" else "Recorte real" }.toTypedArray()) { _, index ->
            val example = list[index]
            clearSelection()
            task("Cargando ejemplo…", { val bytes = client.example(example); Pair(bytes, bitmap(bytes)) }) { (bytes, preview) ->
                imageBytes = bytes
                selectedExample = example
                selectedProfile = example.profile
                imageType.visibility = View.GONE; imageTypeHint.visibility = View.GONE
                sourceLabel.text = "Ejemplo ${index + 1} seleccionado"
                original.setImageBitmap(preview); original.visibility = View.VISIBLE
                message("Ejemplo listo. Pulsa Reconocer braille.")
            }
        }.setNegativeButton("Cancelar", null).show()
    }
    private fun showImageType() {
        imageType.text = "Tipo: " + profileLabels[profileKeys.indexOf(selectedProfile)] + "  ·  Cambiar"
        imageType.visibility = View.VISIBLE
        imageTypeHint.text = when(selectedProfile) {
            "crop" -> "Para una palabra o unas pocas celdas."
            "synthetic" -> "Para páginas braille creadas digitalmente, no fotografiadas."
            else -> "Para una hoja o libro con varias líneas. Recomendado para fotografías."
        }
        imageTypeHint.visibility = View.VISIBLE
    }
    private fun chooseImageType() {
        if (busy || selectedExample != null || imageBytes == null) return
        AlertDialog.Builder(this).setTitle("¿Qué tipo de imagen tienes?")
            .setSingleChoiceItems(profileLabels, profileKeys.indexOf(selectedProfile)) { dialog, index ->
                selectedProfile = profileKeys[index]
                clearResults(); showImageType(); dialog.dismiss()
                message("Imagen lista para reconocer.")
            }.setNegativeButton("Cancelar", null).show()
    }

    private fun chooseGallery() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE); type = "image/*"
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        try { startActivityForResult(intent, 101) } catch (_: Exception) { message("No hay selector de imágenes disponible.") }
    }
    private fun takePhoto() {
        try {
            val dir = File(cacheDir, "capture").apply { mkdirs() }
            val file = File.createTempFile("capture_", ".jpg", dir)
            captureFile = file
            val uri = FileProvider.getUriForFile(this, "$packageName.camera", file)
            val intent = Intent(MediaStore.ACTION_IMAGE_CAPTURE).apply {
                putExtra(MediaStore.EXTRA_OUTPUT, uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION)
                clipData = ClipData.newRawUri("Fotografía", uri)
            }
            startActivityForResult(intent, 102)
        } catch (_: Exception) {
            captureFile?.delete(); captureFile = null; message("No se pudo abrir la cámara.")
        }
    }
    private fun loadPhoto(reader: () -> ByteArray) {
        clearSelection()
        task("Abriendo imagen…", {
            val bytes = reader()
            if (bytes.isEmpty()) throw OfflineError("La imagen está vacía.")
            val image = bitmap(bytes)
            Pair(bytes, image)
        }) { (bytes, image) ->
            imageBytes = bytes; selectedExample = null
            original.setImageBitmap(image); original.visibility = View.VISIBLE
            sourceLabel.text = "Imagen seleccionada"
            selectedProfile = "physical"
            showImageType()
            confirmed.visibility = View.VISIBLE
            confirmed.isChecked = false
            message("Imagen lista. Confirma y pulsa Reconocer braille.")
        }
    }

    @Deprecated("Compatibilidad de resultados del selector y cámara del sistema")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        when (requestCode) {
            101 -> if (resultCode == RESULT_OK) data?.data?.let { uri ->
                loadPhoto { contentResolver.openInputStream(uri)?.use { readBounded(it, MAX_UPLOAD) }
                    ?: throw OfflineError("No se pudo abrir la imagen.") }
            }
            102 -> {
                val file = captureFile; captureFile = null
                if (resultCode == RESULT_OK && file != null) {
                    loadPhoto {
                        try { file.inputStream().use { readBounded(it, MAX_UPLOAD) } }
                        finally { file.delete() }
                    }
                } else file?.delete()
            }
            103 -> {
                val txt = pendingText; pendingText = null
                val uri = data?.data
                if (resultCode == RESULT_OK && uri != null && txt != null) task("Guardando texto…", {
                    contentResolver.openOutputStream(uri)?.use { it.write(txt.toByteArray(Charsets.UTF_8)) }
                        ?: throw OfflineError("No se pudo guardar el texto.")
                }) { message("Texto guardado."); Toast.makeText(this, "Texto completo guardado.", Toast.LENGTH_SHORT).show() }
            }
        }
    }
    override fun onSaveInstanceState(outState: Bundle) {
        // The temporary camera path alone is needed if Android recreates the activity.
        captureFile?.let { outState.putString("cameraPath", it.absolutePath) }
        super.onSaveInstanceState(outState)
    }

    private fun runRecognition() {
        val client = engine ?: return
        val example = selectedExample
        val bytes = imageBytes
        if (example == null && (bytes == null || !confirmed.isChecked)) return
        val profile = example?.profile ?: selectedProfile
        clearResults()
        if (bytes == null) return
        task("Leyendo imagen…", {
            client.infer(bytes, profile) { done, total ->
                if (destroyed) throw OfflineError("Reconocimiento interrumpido.")
                runOnUiThread {
                    if (!isDestroyed && !isFinishing && busy && total > 0) {
                        val percent = ((done.toLong() * 100) / total).toInt().coerceIn(0, 100)
                        progress.isIndeterminate = false; progress.progress = percent
                        message(if (percent == 100) "Organizando el texto…" else "Leyendo imagen… $percent%")
                    }
                }
            }
        }) { result ->
            annotated.setImageBitmap(result.annotated); annotated.visibility = View.VISIBLE
            stats.text = "${result.cells} celdas · ${result.lines} líneas · ${"%.1f".format(Locale.US,result.seconds)} s"
            braille.text = result.braille
            setRecognizedText(result.text)
            val parity = if (example != null && example.profile == profile)
                "\n\nComparación de desarrollo: " + (if (result.braille == example.expected && result.cells == example.expectedCells)
                    "secuencia y cantidad coinciden con ONNX de escritorio." else "hay diferencias con ONNX de escritorio; no se afirma equivalencia.")
                else ""
            android.util.Log.i("BrailleScan", result.warnings + parity)
            details.text = "Las marcas naranjas indican celdas que conviene revisar. Puedes editar el texto si encuentras errores."
            message(if (result.cells > 0) "Lectura de imagen completada."
                else "No se encontró braille. Prueba con una imagen más clara y bien orientada.")
            if (result.cells > 0) scroll.post { scroll.smoothScrollTo(0, outputPanel.top) }
        }
    }
    private fun initVoice() {
        tts = TextToSpeech(this) { code ->
            runOnUiThread {
                if (isDestroyed || isFinishing) return@runOnUiThread
                val engine = tts
                val voice = if (code == TextToSpeech.SUCCESS) engine?.voices?.filter {
                    it.locale.language == "es" && !it.isNetworkConnectionRequired
                }?.sortedByDescending { it.quality }?.firstOrNull() else null
                voiceReady = voice != null && engine?.setVoice(voice) == TextToSpeech.SUCCESS
                voiceStatus.text = if (voiceReady) "Voz local en español disponible."
                    else "Instala una voz española sin conexión en los ajustes de síntesis de voz."
                engine?.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                    override fun onStart(utteranceId: String?) { runOnUiThread {
                        if (currentUtterance(utteranceId)) voiceStatus.text = "Leyendo texto…"
                    } }
                    override fun onDone(utteranceId: String?) { runOnUiThread {
                        if (currentUtterance(utteranceId)) {
                            speechIndex++
                            if (speechIndex >= speechParts.size) stopSpeech("Lectura finalizada.")
                            else speakNext()
                        }
                    } }
                    @Deprecated("Compatibilidad TTS")
                    override fun onError(utteranceId: String?) { runOnUiThread {
                        if (currentUtterance(utteranceId)) stopSpeech("No se pudo continuar la lectura.")
                    } }
                })
                refresh()
            }
        }
    }
    private fun setRecognizedText(value: String) {
        recognizedText = value
        val styled = SpannableString(value)
        var gaps = 0
        var position = value.indexOf(ReaderSpanish.UNKNOWN)
        while (position >= 0) {
            styled.setSpan(BackgroundColorSpan(Color.rgb(255,224,163)), position,
                position + ReaderSpanish.UNKNOWN.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            gaps++
            position = value.indexOf(ReaderSpanish.UNKNOWN, position + ReaderSpanish.UNKNOWN.length)
        }
        transcript.text = styled
        reviewNote.visibility = if (gaps > 0) View.VISIBLE else View.GONE
        reviewNote.text = if (gaps == 1) "Hay un fragmento sin reconocer. Revisa la marca [?]."
            else "Hay $gaps fragmentos sin reconocer. Revisa las marcas [?]."
        val count = Character.codePointCount(value, 0, value.length)
        textCount.text = if (value.isBlank()) "El resultado aparecerá aquí."
            else "$count caracteres · Desliza para leer todo."
        refresh()
    }
    private fun editText() {
        if (busy || recognizedText.isBlank()) return
        stopSpeech(if (voiceReady) "Voz disponible sin conexión." else null)
        val editor = EditText(this).apply {
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE
            setSingleLine(false)
            setHorizontallyScrolling(false)
            gravity = android.view.Gravity.TOP or android.view.Gravity.START
            importantForAutofill = View.IMPORTANT_FOR_AUTOFILL_NO
            isSaveEnabled = false
            setText(recognizedText)
            setSelection(0)
            setPadding(dp(16), dp(12), dp(16), dp(12))
        }
        val dialog = AlertDialog.Builder(this)
            .setTitle("Editar texto completo")
            .setView(editor)
            .setPositiveButton("Guardar cambios") { _, _ -> setRecognizedText(editor.text.toString()) }
            .setNegativeButton("Cancelar", null)
            .create()
        dialog.window?.setSoftInputMode(android.view.WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE)
        dialog.show()
        dialog.window?.setLayout(android.view.ViewGroup.LayoutParams.MATCH_PARENT, android.view.ViewGroup.LayoutParams.MATCH_PARENT)
    }
    private fun currentUtterance(id: String?) =
        !destroyed && reading && id == "${speechGeneration}_${speechIndex}"

    private fun stopSpeech(message: String?) {
        speechGeneration++
        reading = false
        speechParts = emptyList()
        speechIndex = 0
        tts?.stop()
        if (message != null) voiceStatus.text = message
        refresh()
    }
    private fun speakNext() {
        val engine = tts ?: return
        val value = speechParts.getOrNull(speechIndex) ?: return
        // Whitespace-only chunks have no audible content and need no TTS callback.
        if (value.isBlank()) {
            do { speechIndex++ } while (speechIndex < speechParts.size && speechParts[speechIndex].isBlank())
            if (speechIndex == speechParts.size) { stopSpeech("Lectura finalizada."); return }
        }
        if (engine.speak(speechParts[speechIndex], TextToSpeech.QUEUE_FLUSH, null,
                "${speechGeneration}_${speechIndex}") == TextToSpeech.ERROR)
            stopSpeech("No se pudo iniciar la lectura.")
    }
    private fun speakText() {
        val engine = tts ?: return
        if (!voiceReady || recognizedText.isBlank() || reading) return
        val voice = engine.voice
        if (voice == null || voice.isNetworkConnectionRequired || voice.locale.language != "es") {
            voiceStatus.text = "No hay voz local en español disponible."; return
        }
        stopSpeech(null)
        speechParts = SpeechChunks.split(recognizedText.replace(ReaderSpanish.UNKNOWN, " fragmento no reconocido "), minOf(1800, TextToSpeech.getMaxSpeechInputLength()))
        speechIndex = 0
        reading = true
        engine.setSpeechRate(.95f)
        voiceStatus.text = "Leyendo texto completo…"
        refresh()
        speakNext()
    }
    private fun saveText() {
        if (recognizedText.isBlank()) return
        pendingText = recognizedText
        val intent = Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE); type = "text/plain"
            putExtra(Intent.EXTRA_TITLE, "braillescan_texto.txt")
        }
        try { startActivityForResult(intent, 103) } catch (_: Exception) {
            pendingText = null; message("No hay selector de destino disponible.")
        }
    }
    override fun onDestroy() {
        destroyed = true
        tts?.stop(); tts?.shutdown(); tts = null
        executor.execute { engine?.close(); engine = null }
        executor.shutdown()
        if (isFinishing) captureFile?.delete()
        super.onDestroy()
    }
}
