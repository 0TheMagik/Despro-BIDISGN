package com.despro.bidisign

import android.app.Activity
import android.graphics.Bitmap
import android.os.Bundle
import android.os.SystemClock
import android.view.Gravity
import android.view.ViewGroup
import android.widget.Button
import android.widget.EditText
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import java.util.ArrayDeque
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : Activity() {
    private val frameExecutor = Executors.newSingleThreadExecutor()
    private val apiExecutor = Executors.newSingleThreadExecutor()
    private val processingFrame = AtomicBoolean(false)
    private val predictionInFlight = AtomicBoolean(false)
    private val sequence = ArrayDeque<FloatArray>()
    private val apiClient = BisindoApiClient()
    private val decoderLock = Any()

    private lateinit var streamUrlInput: EditText
    private lateinit var modelUrlInput: EditText
    private lateinit var glassUrlInput: EditText
    private lateinit var statusLabel: TextView
    private lateinit var predictionLabel: TextView
    private lateinit var recognizedTextLabel: TextView
    private lateinit var preview: ImageView
    private lateinit var startButton: Button
    private var streamReader: MjpegStreamReader? = null
    private var landmarker: HandLandmarkerProcessor? = null
    private var recognizedText = ""
    private var stableLabel = ""
    private var stableCount = 0
    private var lastCommittedLabel = ""
    private var emptyHandFrames = 0
    private var frameCount = 0
    private var lastPredictionAt = 0L

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(buildUi())
        setStatus("Isi URL stream MJPEG, Cloud model, dan T-Glass; lalu tekan Mulai.")
    }

    private fun buildUi(): ScrollView {
        val content = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(20, 20, 20, 20)
        }
        content.addView(title("BISINDO - T-Glass"))
        content.addView(input("URL stream MJPEG ESP32-CAM", "http://192.168.0.10:81/stream").also {
            streamUrlInput = it
        })
        content.addView(input("Base URL Cloud model", "https://alamat-service-cloud").also {
            modelUrlInput = it
        })
        content.addView(input("Base URL T-Glass", "http://192.168.0.200").also {
            glassUrlInput = it
        })

        startButton = Button(this).apply { text = "Mulai" }
        startButton.setOnClickListener {
            if (streamReader == null) startPipeline() else stopPipeline()
        }
        content.addView(startButton)

        statusLabel = TextView(this)
        predictionLabel = TextView(this)
        recognizedTextLabel = TextView(this)
        content.addView(statusLabel)
        content.addView(predictionLabel)
        content.addView(title("Teks saat ini"))
        content.addView(recognizedTextLabel)

        val textControls = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
        }
        textControls.addView(Button(this).apply {
            text = "Spasi"
            setOnClickListener {
                val current = currentText()
                updateText(if (current.isNotEmpty() && !current.endsWith(" ")) "$current " else current)
            }
        })
        textControls.addView(Button(this).apply {
            text = "Hapus"
            setOnClickListener { updateText(currentText().dropLast(1)) }
        })
        textControls.addView(Button(this).apply {
            text = "Reset"
            setOnClickListener { updateText("") }
        })
        content.addView(textControls)

        preview = ImageView(this).apply {
            adjustViewBounds = true
            scaleType = ImageView.ScaleType.FIT_CENTER
        }
        content.addView(
            preview,
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                600,
            ),
        )
        return ScrollView(this).apply { addView(content) }
    }

    private fun title(value: String) = TextView(this).apply {
        text = value
        textSize = 20f
        setPadding(0, 12, 0, 8)
    }

    private fun input(label: String, hint: String) = EditText(this).apply {
        this.hint = hint
        contentDescription = label
        setSingleLine(true)
        setTextSize(14f)
    }

    private fun startPipeline() {
        val streamUrl = streamUrlInput.text.toString().trim()
        val modelUrl = modelUrlInput.text.toString().trim()
        val glassUrl = glassUrlInput.text.toString().trim()
        if (streamUrl.isBlank() || modelUrl.isBlank() || glassUrl.isBlank()) {
            setStatus("Lengkapi semua URL terlebih dahulu.")
            return
        }

        startButton.isEnabled = false
        setStatus("Memuat Hand Landmarker lokal di HP…")
        frameExecutor.execute {
            try {
                val processor = HandLandmarkerProcessor(applicationContext)
                landmarker = processor
                runOnUiThread {
                    val reader = MjpegStreamReader(
                        onFrame = { bitmap -> processFrame(bitmap, modelUrl, glassUrl) },
                        onError = { message ->
                            runOnUiThread {
                                setStatus("Stream gagal: $message")
                                stopPipeline()
                            }
                        },
                    )
                    streamReader = reader
                    startButton.isEnabled = true
                    startButton.text = "Berhenti"
                    setStatus("Menghubungkan ke stream MJPEG…")
                    reader.start(streamUrl)
                }
            } catch (error: Exception) {
                runOnUiThread {
                    startButton.isEnabled = true
                    setStatus("Gagal memuat Hand Landmarker: ${error.message}")
                }
            }
        }
    }

    private fun processFrame(bitmap: Bitmap, modelUrl: String, glassUrl: String) {
        if (!processingFrame.compareAndSet(false, true)) {
            bitmap.recycle()
            return
        }
        frameExecutor.execute {
            try {
                val result = landmarker?.process(bitmap, SystemClock.elapsedRealtime())
                    ?: return@execute
                val currentTime = SystemClock.elapsedRealtime()
                synchronized(sequence) {
                    if (sequence.size == SEQUENCE_LENGTH) sequence.removeFirst()
                    sequence.addLast(result.features)
                }
                frameCount++

                if (result.handCount == 0) {
                    emptyHandFrames++
                    synchronized(decoderLock) {
                        stableLabel = ""
                        stableCount = 0
                        if (emptyHandFrames >= EMPTY_FRAMES_TO_RELEASE) {
                            lastCommittedLabel = ""
                        }
                    }
                } else {
                    emptyHandFrames = 0
                }

                runOnUiThread {
                    preview.setImageBitmap(bitmap)
                    setStatus("Hand Landmarker berjalan di HP; tangan terdeteksi: ${result.handCount}")
                }

                val snapshot = synchronized(sequence) { sequence.map { it.copyOf() } }
                if (
                    result.handCount > 0 &&
                    snapshot.size == SEQUENCE_LENGTH &&
                    frameCount % PREDICTION_STRIDE == 0 &&
                    currentTime - lastPredictionAt >= MIN_PREDICTION_INTERVAL_MS &&
                    predictionInFlight.compareAndSet(false, true)
                ) {
                    lastPredictionAt = currentTime
                    apiExecutor.execute {
                        try {
                            val prediction = apiClient.predict(modelUrl, snapshot)
                            handlePrediction(prediction, glassUrl)
                        } catch (error: Exception) {
                            runOnUiThread {
                                predictionLabel.text = "Prediksi Cloud gagal: ${error.message}"
                            }
                        } finally {
                            predictionInFlight.set(false)
                        }
                    }
                }
            } catch (error: Exception) {
                runOnUiThread { setStatus("Pemrosesan frame gagal: ${error.message}") }
            } finally {
                processingFrame.set(false)
            }
        }
    }

    private fun handlePrediction(prediction: Prediction, glassUrl: String) {
        runOnUiThread {
            predictionLabel.text =
                "Prediksi: ${prediction.label} (${(prediction.confidence * 100).toInt()}%)"
        }
        if (prediction.confidence < MIN_CONFIDENCE || prediction.label == "-") {
            synchronized(decoderLock) {
                stableLabel = ""
                stableCount = 0
            }
            return
        }

        val shouldCommit = synchronized(decoderLock) {
            if (stableLabel == prediction.label) {
                stableCount++
            } else {
                stableLabel = prediction.label
                stableCount = 1
            }
            if (stableCount >= STABLE_PREDICTIONS && lastCommittedLabel != prediction.label) {
                lastCommittedLabel = prediction.label
                true
            } else {
                false
            }
        }
        if (!shouldCommit) return

        val updatedText = synchronized(decoderLock) {
            recognizedText = appendLabel(recognizedText, prediction.label)
            recognizedText
        }
        runOnUiThread { recognizedTextLabel.text = updatedText.ifEmpty { "(kosong)" } }
        try {
            apiClient.sendText(glassUrl, updatedText)
            runOnUiThread { setStatus("Prediksi dan teks terkirim ke T-Glass.") }
        } catch (error: Exception) {
            runOnUiThread { setStatus("Teks lokal tersimpan; gagal mengirim ke T-Glass: ${error.message}") }
        }
    }

    private fun appendLabel(current: String, label: String): String {
        return if (label.length == 1 && label[0].isLetter()) {
            current + label.uppercase()
        } else {
            val prefix = if (current.isNotEmpty() && !current.endsWith(" ")) "$current " else current
            "$prefix${label.trim()} "
        }
    }

    private fun updateText(newText: String) {
        synchronized(decoderLock) {
            recognizedText = newText
        }
        recognizedTextLabel.text = newText.ifEmpty { "(kosong)" }
        val url = glassUrlInput.text.toString().trim()
        if (url.isBlank()) return
        apiExecutor.execute {
            try {
                apiClient.sendText(url, newText)
                runOnUiThread { setStatus("Teks diperbarui di T-Glass.") }
            } catch (error: Exception) {
                runOnUiThread { setStatus("Gagal memperbarui teks T-Glass: ${error.message}") }
            }
        }
    }

    private fun currentText(): String = synchronized(decoderLock) { recognizedText }

    private fun stopPipeline() {
        streamReader?.stop()
        streamReader = null
        frameExecutor.execute {
            landmarker?.close()
            landmarker = null
            synchronized(sequence) { sequence.clear() }
        }
        startButton.text = "Mulai"
        startButton.isEnabled = true
        setStatus("Pipeline dihentikan.")
    }

    private fun setStatus(message: String) {
        statusLabel.text = message
    }

    override fun onDestroy() {
        streamReader?.stop()
        frameExecutor.execute { landmarker?.close() }
        frameExecutor.shutdown()
        apiExecutor.shutdown()
        super.onDestroy()
    }

    private companion object {
        const val SEQUENCE_LENGTH = 90
        const val PREDICTION_STRIDE = 5
        const val MIN_PREDICTION_INTERVAL_MS = 500L
        const val MIN_CONFIDENCE = 0.86
        const val STABLE_PREDICTIONS = 2
        const val EMPTY_FRAMES_TO_RELEASE = 8
    }
}
