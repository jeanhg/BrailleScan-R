package pe.edu.unmsm.braillescan

import android.content.Context
import android.graphics.*
import ai.onnxruntime.*
import java.io.ByteArrayOutputStream
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import org.json.JSONObject
import kotlin.math.round

internal const val MAX_UPLOAD = 12 * 1024 * 1024
internal class OfflineError(message: String) : Exception(message)
internal fun readBounded(input: InputStream, limit: Int): ByteArray {
    val out = ByteArrayOutputStream()
    val chunk = ByteArray(32768)
    while (true) {
        val n = input.read(chunk)
        if (n < 0) break
        if (out.size() + n > limit) throw OfflineError("Archivo demasiado grande.")
        out.write(chunk, 0, n)
    }
    return out.toByteArray()
}
internal data class Example(val id: String, val label: String, val profile: String, val filename: String,
                            val sha: String, val expected: String, val expectedCells: Int)
internal data class Recognition(val model: String, val cells: Int, val lines: Int, val views: Int,
                                val seconds: Double, val braille: String, val text: String,
                                val annotated: Bitmap, val warnings: String)
internal class OfflineEngine(private val context: Context) : AutoCloseable {
    private val assets = context.assets
    private val env = OrtEnvironment.getEnvironment()
    private val metadata = JSONObject(assets.open("offline/models.json").bufferedReader(Charsets.UTF_8).use { it.readText() })
    private val reservedFiles = hashes("reserved_file_sha256.txt", "reserved_file_sha256_sha")
    private val reservedRgb = hashes("reserved_rgb_sha256.txt", "reserved_rgb_sha256_sha")
    private var session: OrtSession? = null
    private var active = ""
    private val input = ByteBuffer.allocateDirect(3 * BrailleCore.SIZE * BrailleCore.SIZE * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()
    val examples: List<Example>
    init {
        check(metadata.getString("status") == "OFFLINE_EXPORT_READY")
        check(metadata.getString("dataset_id") == "20261209T173121Z_3750c5")
        check(metadata.getString("ort_version") == "1.23.2")
        val arr = metadata.getJSONArray("examples")
        examples = (0 until arr.length()).map {
            val x = arr.getJSONObject(it)
            Example(x.getString("id"), x.getString("label"), x.getString("profile"), x.getString("file"),
                x.getString("sha256"), x.getString("onnx_braille"), x.getInt("onnx_cells"))
        }
    }
    private fun hex(bytes: ByteArray) = bytes.joinToString("") { "%02x".format(it.toInt() and 255) }
    private fun sha(bytes: ByteArray) = hex(MessageDigest.getInstance("SHA-256").digest(bytes))
    private fun hashes(file: String, field: String): Set<String> {
        val bytes = assets.open("offline/$file").use { readBounded(it, 2*1024*1024) }
        check(sha(bytes) == metadata.getString(field)) {"Lista de exclusión modificada."}
        return String(bytes, Charsets.UTF_8).lineSequence().filter { it.isNotBlank() }.toSet()
    }
    fun example(e: Example): ByteArray {
        val bytes = assets.open("offline/${e.filename}").use { readBounded(it, MAX_UPLOAD) }
        check(sha(bytes) == e.sha) {"Ejemplo alterado."}
        return bytes
    }
    private fun load(name: String): OrtSession {
        if (active == name && session != null) return session!!
        close()
        val model = metadata.getJSONObject("models").getJSONObject(name)
        val expectedSource = if (name == "desarrollo_v43")
            "2e35afb8ada027ba47c7cda465b3e1036c1df1bedaa5707aad6005af0c4dd49e"
        else "ffaf6dfb0b2a30e4802013b386a27b55b3fd3b6de685dfca8d489f001f6e6264"
        check(model.getString("source_sha256") == expectedSource) {"Modelo de origen inesperado."}
        val bytes = assets.open("offline/$name.onnx").use { readBounded(it, 32 * 1024 * 1024) }
        check(sha(bytes) == model.getString("onnx_sha256")) {"Modelo ONNX modificado."}
        val opts = OrtSession.SessionOptions()
        try {
            opts.setIntraOpNumThreads(minOf(4, Runtime.getRuntime().availableProcessors()))
            opts.setInterOpNumThreads(1)
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            opts.setMemoryPatternOptimization(true)
            val s = env.createSession(bytes, opts)
            try {
                check(s.inputNames.size == 1 && s.outputNames.size == 1)
                val inp = s.inputInfo.values.first().info as TensorInfo
                val out = s.outputInfo.values.first().info as TensorInfo
                check(inp.shape.contentEquals(longArrayOf(1,3,768,768)) && inp.type == OnnxJavaType.FLOAT) {"Entrada ONNX inesperada."}
                check(out.shape.contentEquals(longArrayOf(1,67,12096)) && out.type == OnnxJavaType.FLOAT) {"Salida ONNX inesperada."}
                session = s; active = name
                return s
            } catch (t: Throwable) { s.close(); throw t }
        } finally { opts.close() }
    }
    private fun checkPhoto(bytes: ByteArray, bm: Bitmap) {
        if (sha(bytes) in reservedFiles) throw OfflineError("Imagen de una partición reservada.")
        val digest = MessageDigest.getInstance("SHA-256")
        val row = IntArray(bm.width)
        val rgb = ByteArray(3*bm.width)
        for (y in 0 until bm.height) {
            bm.getPixels(row,0,bm.width,0,y,bm.width,1)
            for (x in row.indices) {
                val p = row[x]
                rgb[3*x]=(p shr 16).toByte();rgb[3*x+1]=(p shr 8).toByte();rgb[3*x+2]=p.toByte()
            }
            digest.update(rgb)
        }
        if (hex(digest.digest()) in reservedRgb) throw OfflineError("Píxeles de una partición reservada.")
    }
    fun decode(bytes: ByteArray): Bitmap {
        if (bytes.isEmpty() || bytes.size > MAX_UPLOAD) throw OfflineError("Máximo 12 MB.")
        val jpeg = bytes.size >= 3 && bytes[0] == 0xff.toByte() && bytes[1] == 0xd8.toByte()
        val png = bytes.size >= 8 && bytes.sliceArray(0..7).contentEquals(byteArrayOf(0x89.toByte(),80,78,71,13,10,26,10))
        val webp = bytes.size >= 12 && String(bytes,0,4,Charsets.US_ASCII)=="RIFF" && String(bytes,8,4,Charsets.US_ASCII)=="WEBP"
        if (!jpeg && !png && !webp) throw OfflineError("Usa JPG, PNG o WebP.")
        val decoded = ImageDecoder.decodeBitmap(ImageDecoder.createSource(ByteBuffer.wrap(bytes))) { d,info,_ ->
            val w=info.size.width;val h=info.size.height
            if (w.toLong()*h > 16_000_000 || minOf(w,h)<32 || maxOf(w,h).toDouble()/minOf(w,h)>5)
                throw OfflineError("Máximo 16 MP; proporción máxima 5:1 y lado mínimo 32 px.")
            d.allocator=ImageDecoder.ALLOCATOR_SOFTWARE
            d.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB))
        }
        // Always RGB over white, matching the server's conversion for transparent images.
        val result = if (!decoded.hasAlpha()) decoded else {
            val opaque = Bitmap.createBitmap(decoded.width, decoded.height, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(opaque); canvas.drawColor(Color.WHITE); canvas.drawBitmap(decoded,0f,0f,null)
            decoded.recycle(); opaque
        }
        try { checkPhoto(bytes,result); return result } catch (t: Throwable) { result.recycle(); throw t }
    }
    private fun predict(s: OrtSession, tile: IntArray, view: Int): List<BrailleCore.Cell> {
        BrailleCore.tensor(tile,input)
        OnnxTensor.createTensor(env,input,longArrayOf(1,3,768,768)).use { t ->
            s.run(mapOf(s.inputNames.first() to t)).use { res ->
                val y=res[0] as OnnxTensor
                return BrailleCore.decode(y.floatBuffer,view)
            }
        }
    }
    fun infer(bytes: ByteArray, profile: String, progress: (Int,Int)->Unit): Recognition {
        require(profile in setOf("synthetic","crop","physical"))
        val start=System.nanoTime()
        val model=if(profile=="synthetic") "desarrollo_v43" else "piloto_v41"
        val bm=decode(bytes)
        try {
            val s=load(model)
            val ow=bm.width;val oh=bm.height
            val src=IntArray(ow*oh)
            bm.getPixels(src,0,ow,0,0,ow,oh)
            val cells=ArrayList<BrailleCore.Cell>()
            var num=0;val total: Int
            val crop=profile=="crop"
            val w=if(crop) maxOf(1,round(ow*512.0/maxOf(ow,oh)).toInt()) else 1536
            val h=if(crop) maxOf(1,round(oh*512.0/maxOf(ow,oh)).toInt()) else maxOf(1,round(oh*1536.0/ow).toInt())
            val page=BrailleCore.lanczos(src,ow,oh,w,h)
            if(crop){
                total=1
                val ox=(512-w)/2;val oy=(512-h)/2
                val tile=IntArray(512*512){BrailleCore.GRAY}
                for(y in 0 until h) System.arraycopy(page,y*w,tile,(y+oy)*512+ox,w)
                progress(0,total)
                for(c in predict(s,tile,0)) BrailleCore.project(c,0,0,w,h,w,h,true,ox,oy)?.let{cells.add(it)}
                num=1;progress(num,total)
            }else{
                val xs=BrailleCore.intervals(w);val ys=BrailleCore.intervals(h)
                total=xs.size*ys.size
                for(y in ys)for(x in xs){
                    if(Thread.currentThread().isInterrupted)throw OfflineError("Reconocimiento interrumpido.")
                    val rw=minOf(512,w-x);val rh=minOf(512,h-y)
                    val tile=IntArray(512*512){BrailleCore.GRAY}
                    for(j in 0 until rh)System.arraycopy(page,(y+j)*w+x,tile,j*512,rw)
                    progress(num,total)
                    for(c in predict(s,tile,num))BrailleCore.project(c,x,y,rw,rh,w,h,false,0,0)?.let{cells.add(it)}
                    if(cells.size>20_000)throw OfflineError("Demasiadas propuestas. Divide la página.")
                    num++;progress(num,total)
                }
            }
            val merged=BrailleCore.merge(cells)
            if(merged.size>2500)throw OfflineError("Demasiadas celdas. Divide la página.")
            val rows=BrailleCore.layout(merged,ow,oh)
            val decoded=ReaderSpanish.decode(rows)
            val unicode=BrailleCore.unicode(rows)
            val factor=minOf(1.0,1600.0/maxOf(ow,oh))
            val preview=Bitmap.createBitmap(maxOf(1,(ow*factor).toInt()),maxOf(1,(oh*factor).toInt()),Bitmap.Config.ARGB_8888)
            val canvas=Canvas(preview)
            canvas.drawBitmap(bm,null,Rect(0,0,preview.width,preview.height),Paint(Paint.FILTER_BITMAP_FLAG))
            val paint=Paint(Paint.ANTI_ALIAS_FLAG)
            for(c in merged){
                paint.style=Paint.Style.STROKE;paint.strokeWidth=2f
                paint.color=if(c.score<.5||c.alternatives.isNotEmpty())Color.rgb(255,152,0) else Color.GREEN
                val x1=(c.x1*preview.width).toFloat();val y1=(c.y1*preview.height).toFloat()
                canvas.drawRect(x1,y1,(c.x2*preview.width).toFloat(),(c.y2*preview.height).toFloat(),paint)
                paint.style=Paint.Style.FILL;paint.textSize=12f;paint.color=Color.RED
                canvas.drawText(c.mask.toString(),x1,maxOf(12f,y1-2),paint)
            }
            val note=when(profile){
                "synthetic"->"Modelo especializado en imágenes sintéticas."
                "crop"->"Perfil ajustado sobre cinco recortes conocidos; el español de otras lenguas puede no corresponder al original."
                else->"Página física completa experimental, sin evaluación independiente."
            }
            val warnings=listOf("Inferencia offline FP32 por CPU. Resultado experimental; puede omitir o confundir celdas.",
                note,"Confianzas no calibradas. Revisa el texto y no lo uses en documentación importante.",
                "Celdas con confianza menor a 0.50 o alternativas: ${merged.count{it.score<.5||it.alternatives.isNotEmpty()}}.",
                "Decodificador de signografía básica del generador, no traducción oficial.") + decoded.warnings
            return Recognition(model,merged.size,rows.size,total,(System.nanoTime()-start)/1e9,unicode,
                decoded.value,preview,warnings.joinToString("\n"))
        } finally { bm.recycle() }
    }
    override fun close(){ session?.close();session=null;active="" }
}
