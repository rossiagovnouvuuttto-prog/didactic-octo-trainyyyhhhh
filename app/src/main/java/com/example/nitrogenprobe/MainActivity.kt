package com.example.nitrogenprobe

import android.app.Activity
import android.app.ActivityManager
import android.content.Intent
import android.os.Bundle
import android.os.Build
import android.net.Uri
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.widget.*
import ai.onnxruntime.*
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.util.concurrent.Executors
import kotlin.math.ceil

class MainActivity : Activity() {
    private lateinit var log: TextView
    private lateinit var pick: Button
    private lateinit var demo: Button
    private lateinit var imageButton: Button
    private lateinit var rgbDemo: Button
    private lateinit var mode: Spinner
    private var imageUri: Uri? = null
    private val worker = Executors.newSingleThreadExecutor()
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(24,24,24,24) }
        pick = Button(this).apply { text = "Выбрать ONNX-модель"; setOnClickListener {
            startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).apply { addCategory(Intent.CATEGORY_OPENABLE); type = "*/*" }, 1)
        } }
        demo = Button(this).apply { text = "Тестовый MatMul (не NitroGen)"; setOnClickListener { launch(null) } }
        imageButton = Button(this).apply { text = "Выбрать тестовое изображение"; setOnClickListener {
            startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).apply { addCategory(Intent.CATEGORY_OPENABLE); type = "image/*" }, 2)
        } }
        rgbDemo = Button(this).apply { text = "Тест RGB 256 × 256 (не NitroGen)"; setOnClickListener { launch(null, "rgb_demo.onnx") } }
        mode = Spinner(this).apply { adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item, listOf("RGB [0,1]", "RGB [-1,1]", "RGB [0,255]")) }
        log = TextView(this).apply { textSize = 15f; setTextIsSelectable(true) }
        val mem = ActivityManager.MemoryInfo(); (getSystemService(ACTIVITY_SERVICE) as ActivityManager).getMemoryInfo(mem)
        log.text = "${Build.MODEL}\nAndroid ${Build.VERSION.RELEASE}\nRAM: ${mem.totalMem / 1048576} MiB; свободно: ${mem.availMem / 1048576} MiB\nCPU backend, 4 потока.\nВыберите самостоятельный ONNX-файл со статическими входами FLOAT или INT64."
        root.addView(imageButton); root.addView(mode); root.addView(pick); root.addView(demo); root.addView(rgbDemo); root.addView(ScrollView(this).apply { addView(log) }); setContentView(root)
    }
    @Deprecated("legacy result API") override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode,resultCode,data)
        if(resultCode == RESULT_OK) data?.data?.let {
            if(requestCode == 1) launch(it)
            if(requestCode == 2) { imageUri = it; log.text = "Изображение выбрано. Запусти RGB-тест или выбери ONNX." }
        }
    }
    private fun launch(uri: Uri?, asset: String = "demo.onnx") {
        val selectedImage = imageUri
        val normalization = mode.selectedItemPosition
        val controls = listOf(pick, demo, imageButton, rgbDemo, mode)
        controls.forEach { it.isEnabled = false }
        log.text = "Загрузка модели…"
        worker.execute {
            val file = File(cacheDir, "probe.onnx")
            try {
                val stream = if(uri == null) assets.open(asset) else contentResolver.openInputStream(uri) ?: error("Не удалось открыть файл")
                stream.use { input -> file.outputStream().use { input.copyTo(it) } }
                val report = benchmark(file, selectedImage, normalization)
                runOnUiThread { log.text = report }
            } catch(e: Exception) { runOnUiThread { log.text = "Ошибка: ${e.javaClass.simpleName}: ${e.message}" } }
            finally { file.delete(); runOnUiThread { controls.forEach { it.isEnabled = true } } }
        }
    }
    private fun loadRgb(uri: Uri?, normalization: Int, nchw: Boolean): FloatArray {
        val size = 256
        val pixels = IntArray(size * size)
        if (uri == null) {
            for (y in 0 until size) for (x in 0 until size)
                pixels[y * size + x] = android.graphics.Color.rgb(x, y, 64)
        } else {
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
            require(bounds.outWidth > 0 && bounds.outHeight > 0) { "Невозможно прочитать изображение" }
            var sample = 1
            while (maxOf(bounds.outWidth, bounds.outHeight) / sample > 1024) sample *= 2
            val original = contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = sample }) } ?: error("Не удалось декодировать изображение")
            val scaled = Bitmap.createScaledBitmap(original, size, size, true)
            try { scaled.getPixels(pixels, 0, size, 0, 0, size, size) }
            finally { if (scaled !== original) scaled.recycle(); original.recycle() }
        }
        val data = FloatArray(size * size * 3)
        for (i in pixels.indices) for (c in 0..2) {
            val v = ((pixels[i] shr (16 - c * 8)) and 255).toFloat()
            data[if (nchw) c * pixels.size + i else i * 3 + c] = when(normalization) { 1 -> v / 127.5f - 1f; 2 -> v; else -> v / 255f }
        }
        return data
    }
    private fun benchmark(file: File, uri: Uri?, normalization: Int): String {
        val env = OrtEnvironment.getEnvironment()
        val begin = System.nanoTime()
        OrtSession.SessionOptions().use { opts ->
            opts.setIntraOpNumThreads(4)
            env.createSession(file.absolutePath, opts).use { session ->
                val loadMs = (System.nanoTime()-begin)/1e6
                val inputs = linkedMapOf<String,OnnxTensor>()
                val rgbNames = mutableListOf<String>()
                try {
                    for ((name,node) in session.inputInfo) {
                        val info = node.info as? TensorInfo ?: error("Вход $name не тензор")
                        val shape = info.shape
                        var n = 1L
                        for (d in shape) { require(d > 0 && d <= 4_000_000L && n <= 4_000_000L / d) { "Динамический или слишком большой вход $name: ${shape.contentToString()}" }; n *= d }
                        inputs[name] = when(info.type) {
                            OnnxJavaType.FLOAT -> {
                                val nchw = shape.contentEquals(longArrayOf(1,3,256,256))
                                val nhwc = shape.contentEquals(longArrayOf(1,256,256,3))
                                val values = if(nchw || nhwc) { rgbNames.add(name); loadRgb(uri, normalization, nchw) } else FloatArray(n.toInt())
                                OnnxTensor.createTensor(env,FloatBuffer.wrap(values),shape)
                            }
                            OnnxJavaType.INT64 -> OnnxTensor.createTensor(env,LongBuffer.wrap(LongArray(n.toInt())),shape)
                            else -> error("Неподдерживаемый тип ${info.type} у $name")
                        }
                    }
                    repeat(3) { session.run(inputs).use { } }
                    val outputInfo = session.run(inputs).use { result ->
                        session.outputInfo.keys.joinToString("; ") { name ->
                            val value = result.get(name).orElse(null)
                            val tensor = value as? OnnxTensor
                            val info = tensor?.info as? TensorInfo
                            if (tensor != null && info?.type == OnnxJavaType.FLOAT) {
                                val buf = tensor.floatBuffer
                                val preview = (0 until minOf(6,buf.remaining())).map { "%.5f".format(java.util.Locale.US,buf.get()) }
                                "$name ${info.shape.contentToString()} $preview"
                            } else "$name (${info?.type})"
                        }
                    }
                    val times = List(20) {
                        val t = System.nanoTime(); session.run(inputs).use { }; (System.nanoTime()-t)/1e6
                    }.sorted()
                    return buildString {
                        appendLine("Модель: ${file.length()/1048576.0} MiB")
                        appendLine("Backend: CPU; 4 потока")
                        appendLine("RGB-входы: $rgbNames; остальные входы — нули")
                        appendLine("Источник RGB: ${if(uri == null) "тестовый градиент" else "выбранное изображение"}; режим $normalization")
                        appendLine("Выходы (первые значения): $outputInfo")
                        appendLine("Загрузка: %.1f ms".format(loadMs))
                        appendLine("Медиана: %.2f ms".format((times[9]+times[10])/2))
                        appendLine("P95: %.2f ms".format(times[ceil(times.size*0.95).toInt()-1]))
                        appendLine("Среднее: %.2f ms".format(times.average()))
                        appendLine("3 прогрева + 20 измерений")
                        appendLine("Входы: ${session.inputInfo.keys}")
                        appendLine("Выходы: ${session.outputInfo.keys}")
                        appendLine("Это не тест игры или полной системы захвата экрана.")
                    }
                } finally { inputs.values.forEach { it.close() } }
            }
        }
    }
    override fun onDestroy() { worker.shutdown(); super.onDestroy() }
}
