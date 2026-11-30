package com.despro.bidisign

import org.json.JSONArray
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL

data class Prediction(
    val label: String,
    val confidence: Double,
)

class BisindoApiClient {
    fun predict(modelBaseUrl: String, sequence: List<FloatArray>): Prediction {
        val frames = JSONArray()
        sequence.forEach { frame ->
            val values = JSONArray()
            frame.forEach { value -> values.put(value.toDouble()) }
            frames.put(values)
        }
        val body = JSONObject().put("instances", JSONArray().put(frames)).toString()
        val response = postJson(endpoint(modelBaseUrl, "/predict"), body)
        val first = response.getJSONArray("predictions").optJSONObject(0)
            ?: throw IllegalStateException("Respons Cloud tidak berisi prediksi.")
        return Prediction(
            label = first.optString("label", "-"),
            confidence = first.optDouble("confidence", 0.0),
        )
    }

    fun sendText(glassBaseUrl: String, text: String) {
        require(text.toByteArray(Charsets.UTF_8).size <= MAX_GLASS_TEXT_BYTES) {
            "Teks melebihi batas T-Glass 400 byte."
        }
        val body = JSONObject().put("text", text).toString()
        val response = postJson(endpoint(glassBaseUrl, "/text"), body)
        check(response.optString("status") == "ok") {
            "T-Glass menolak teks: $response"
        }
    }

    private fun postJson(url: String, body: String): JSONObject {
        val connection = (URL(url).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = HTTP_TIMEOUT_MS
            readTimeout = HTTP_TIMEOUT_MS
            doOutput = true
            setRequestProperty("Content-Type", "application/json; charset=utf-8")
        }
        try {
            connection.outputStream.use {
                it.write(body.toByteArray(Charsets.UTF_8))
            }
            val status = connection.responseCode
            val stream = if (status in 200..299) connection.inputStream else connection.errorStream
            val responseText = stream?.bufferedReader(Charsets.UTF_8)?.use { it.readText() }.orEmpty()
            if (status !in 200..299) {
                throw IllegalStateException("HTTP $status: $responseText")
            }
            return JSONObject(responseText)
        } finally {
            connection.disconnect()
        }
    }

    private fun endpoint(baseUrl: String, suffix: String): String {
        val base = baseUrl.trim().trimEnd('/')
        require(base.startsWith("http://") || base.startsWith("https://")) {
            "URL harus diawali http:// atau https://."
        }
        return if (base.endsWith(suffix)) base else "$base$suffix"
    }

    private companion object {
        const val HTTP_TIMEOUT_MS = 8_000
        const val MAX_GLASS_TEXT_BYTES = 400
    }
}
