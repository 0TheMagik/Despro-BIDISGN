package com.despro.bidisign

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.atomic.AtomicBoolean

class MjpegStreamReader(
    private val onFrame: (Bitmap) -> Unit,
    private val onError: (String) -> Unit,
) {
    private val running = AtomicBoolean(false)
    @Volatile private var connection: HttpURLConnection? = null
    @Volatile private var worker: Thread? = null

    fun start(streamUrl: String) {
        if (!running.compareAndSet(false, true)) return

        worker = Thread({
            try {
                val http = (URL(streamUrl).openConnection() as HttpURLConnection).apply {
                    connectTimeout = 5_000
                    readTimeout = 0
                    requestMethod = "GET"
                    connect()
                }
                connection = http
                if (http.responseCode !in 200..299) {
                    throw IllegalStateException("Stream membalas HTTP ${http.responseCode}")
                }

                BufferedInputStream(http.inputStream).use { input ->
                    readJpegs(input)
                }
                if (running.get()) {
                    throw IllegalStateException("Stream MJPEG terputus.")
                }
            } catch (error: Exception) {
                if (running.get()) {
                    onError(error.message ?: "Gagal membaca stream MJPEG.")
                }
            } finally {
                connection?.disconnect()
                connection = null
                running.set(false)
            }
        }, "mjpeg-reader").apply {
            isDaemon = true
            start()
        }
    }

    fun stop() {
        running.set(false)
        connection?.disconnect()
        worker?.interrupt()
        worker = null
    }

    private fun readJpegs(input: BufferedInputStream) {
        val frame = ByteArrayOutputStream()
        var previous = -1
        var insideJpeg = false

        while (running.get()) {
            val current = input.read()
            if (current < 0) break

            if (!insideJpeg) {
                if (previous == JPEG_PREFIX && current == JPEG_START) {
                    frame.reset()
                    frame.write(JPEG_PREFIX)
                    frame.write(JPEG_START)
                    insideJpeg = true
                }
            } else {
                frame.write(current)
                if (previous == JPEG_PREFIX && current == JPEG_END) {
                    val bytes = frame.toByteArray()
                    val bitmap = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
                    if (bitmap != null) onFrame(bitmap)
                    frame.reset()
                    insideJpeg = false
                } else if (frame.size() > MAX_JPEG_BYTES) {
                    frame.reset()
                    insideJpeg = false
                }
            }
            previous = current
        }
    }

    private companion object {
        const val JPEG_PREFIX = 0xFF
        const val JPEG_START = 0xD8
        const val JPEG_END = 0xD9
        const val MAX_JPEG_BYTES = 5 * 1024 * 1024
    }
}
