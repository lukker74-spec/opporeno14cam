package com.reno14.freshcam

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.os.SystemClock
import android.util.Base64
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

data class NeuralProcessResult(
    val bitmap: Bitmap,
    val modeApplied: String
)

/**
 * Motore AI Locale Full-Res v23 — GPU OpenGL ES 2.0 (~0.15-0.30s reali anche in APK Debug):
 * - Sposta tutta l'elaborazione (rotazione + zoom digitale + profilo colore + Local HDR +
 *   denoise ombre + clarity + micro-nitidezza + vibrance) sulla GPU Mali del Reno 14.
 * - Zero cicli Kotlin da 12 milioni di pixel su CPU in Debug mode!
 * - Fallback automatico su CPU intera leggera solo se EGL non è disponibile.
 */
class NeuralSuperResEngine(private val context: Context) {
    private val tfliteRunner = TfliteSuperResRunner(context, "pl_f28b5.tflite")

    fun processSingleFrame(
        sourceFrame: Bitmap,
        rotationDegrees: Int,
        profile: CameraProfile,
        profileIntensity: Float,
        brightnessBoost: Float,
        aiPreset: UnifiedAiPreset,
        activeHardwareExtension: String?,
        activeLens: LensType,
        displayZoom: Float,
        digitalExtraZoom: Float,
        cloudEndpointUrl: String,
        cloudApiKey: String,
        postSavePolish: Boolean
    ): NeuralProcessResult {
        val t0 = SystemClock.elapsedRealtime()
        val isTeleLens = activeLens == LensType.TELE_50MP || displayZoom >= 3.45f
        val isHighZoom = displayZoom >= 6.5f
        val applyLocalAi = aiPreset.isEnabled && !aiPreset.isCloud
        val level = aiPreset.level

        val shadowLift = when (level) {
            1 -> 0.24f
            2 -> 0.40f
            else -> 0.56f
        }
        val highlightRec = when (level) {
            1 -> 0.14f
            2 -> 0.25f
            else -> 0.36f
        }
        val zoomClarityBonus = if (isHighZoom) 0.14f else if (isTeleLens) 0.06f else 0.0f
        val clarityGain = when (level) {
            1 -> 0.18f + zoomClarityBonus
            2 -> 0.28f + zoomClarityBonus
            else -> 0.38f + zoomClarityBonus
        }
        val zoomSharpBonus = if (isHighZoom) 0.20f else if (isTeleLens) 0.08f else 0.0f
        val fineSharpGain = when (level) {
            1 -> 0.30f + zoomSharpBonus
            2 -> 0.46f + zoomSharpBonus
            else -> 0.62f + zoomSharpBonus
        }
        val vibrance = when (level) {
            1 -> 0.12f
            2 -> 0.20f
            else -> 0.28f
        }
        val contrastCurve = when (level) {
            1 -> 0.045f
            2 -> 0.072f
            else -> 0.098f
        }
        val noiseGate = if (isHighZoom) 4.0f else if (isTeleLens) 3.4f else 3.0f

        val cm = profile.toColorMatrix(strength = profileIntensity, brightnessOffset = brightnessBoost).values

        val gpuParams = GlPhotoEnhancer.GpuParams(
            applyAi = applyLocalAi,
            shadowLift = shadowLift,
            highlightRecover = highlightRec,
            clarityGain = clarityGain,
            fineSharpGain = fineSharpGain,
            vibranceBoost = vibrance,
            contrastCurve = contrastCurve,
            noiseGate = noiseGate,
            zoomFactor = digitalExtraZoom.coerceIn(1.0f, 4.0f),
            rotationDegrees = rotationDegrees,
            colorMatrixValues = cm,
            postSavePolish = postSavePolish
        )

        var working = GlPhotoEnhancer.enhanceOnGpu(sourceFrame, gpuParams)
        var usedGpu = working != null

        if (working == null) {
            usedGpu = false
            working = fallbackCpuProcess(
                sourceFrame = sourceFrame,
                rotationDegrees = rotationDegrees,
                digitalExtraZoom = digitalExtraZoom,
                profile = profile,
                profileIntensity = profileIntensity,
                brightnessBoost = brightnessBoost,
                applyLocalAi = applyLocalAi,
                level = level,
                postSavePolish = postSavePolish
            )
        }

        val parts = mutableListOf<String>()
        if (activeHardwareExtension != null) parts.add(activeHardwareExtension)

        if (!aiPreset.isEnabled) {
            parts.add(if (isTeleLens) "Tele (AI Off)" else "Ottica Pura (AI Off)")
        } else if (!aiPreset.isCloud) {
            val secStr = String.format(Locale.US, "%.2fs", (SystemClock.elapsedRealtime() - t0) / 1000.0)
            val hwTag = if (usedGpu) "GPU" else "CPU"
            parts.add("AI Locale ${aiPreset.shortBadge.removePrefix("AI ")} ($secStr $hwTag)")
        } else {
            val cloudAlpha = if (level >= 3) 1.0f else 0.80f
            val (cloudBmp, statusMsg) = tryCloudSuperRes(
                source = working,
                endpointUrl = cloudEndpointUrl,
                apiKey = cloudApiKey,
                blendStrength = cloudAlpha
            )
            if (cloudBmp != null) {
                if (cloudBmp !== working && working !== sourceFrame && !working.isRecycled) working.recycle()
                working = cloudBmp
            }
            parts.add(statusMsg)
        }

        if (aiPreset == UnifiedAiPreset.TFLITE_EDSR_2X || aiPreset == UnifiedAiPreset.REAL_ESRGAN_4X) {
            val blend = if (isHighZoom) 0.90f else 0.78f
            val (srBmp, srLabel) = tfliteRunner.enhanceBitmap(
                source = working,
                preferEsrgan4x = (aiPreset == UnifiedAiPreset.REAL_ESRGAN_4X),
                blendStrength = blend
            )
            if (srBmp != null) {
                if (srBmp !== working && working !== sourceFrame && !working.isRecycled) {
                    working.recycle()
                }
                working = srBmp
                val secStr = String.format(Locale.US, "%.2fs", (SystemClock.elapsedRealtime() - t0) / 1000.0)
                parts.add("$srLabel ($secStr)")
            } else {
                val errTxt = tfliteRunner.getLastErrorSummary()
                parts.add(if (errTxt.isNotBlank()) "TFLite err [$errTxt] (GPU)" else "TFLite non trovato (fallback GPU)")
            }
        }

        return NeuralProcessResult(
            bitmap = working,
            modeApplied = parts.joinToString(" · ")
        )
    }

    private fun fallbackCpuProcess(
        sourceFrame: Bitmap,
        rotationDegrees: Int,
        digitalExtraZoom: Float,
        profile: CameraProfile,
        profileIntensity: Float,
        brightnessBoost: Float,
        applyLocalAi: Boolean,
        level: Int,
        postSavePolish: Boolean
    ): Bitmap {
        var working = if (rotationDegrees != 0) {
            val m = Matrix().apply { postRotate(rotationDegrees.toFloat()) }
            Bitmap.createBitmap(sourceFrame, 0, 0, sourceFrame.width, sourceFrame.height, m, true)
        } else {
            sourceFrame.copy(Bitmap.Config.ARGB_8888, true)
        }

        if (digitalExtraZoom > 1.03f) {
            val cropped = cropOpticalCenterProportional(working, digitalExtraZoom)
            if (cropped !== working && !working.isRecycled) working.recycle()
            working = cropped
        }

        if (profile != CameraProfile.NATURAL || abs(brightnessBoost) >= 0.005f) {
            val graded = profile.applyToBitmap(working, strength = profileIntensity, brightnessBoost = brightnessBoost)
            if (graded !== working && !working.isRecycled) working.recycle()
            working = graded
        }

        if (applyLocalAi || postSavePolish) {
            val strength = if (applyLocalAi) (0.045 + level * 0.022) else 0.018
            val shadowLift = if (applyLocalAi) (14.0 + level * 8.0) else 0.0
            val lut = IntArray(256)
            for (v in 0..255) {
                val n = v / 255.0
                val s = n - strength * sin(2.0 * Math.PI * n)
                val sh = if (v < 110) ((110 - v) / 110.0) * ((110 - v) / 110.0) * (v / 28.0).coerceAtMost(1.0) * shadowLift else 0.0
                var outV = (s * 255.0 + sh).toInt()
                if (outV < 0) outV = 0 else if (outV > 255) outV = 255
                lut[v] = outV
            }
            val w = working.width
            val h = working.height
            val strip = 256
            val buf = IntArray(w * strip)
            var y = 0
            while (y < h) {
                val sh = min(strip, h - y)
                working.getPixels(buf, 0, w, 0, y, w, sh)
                val cnt = w * sh
                var i = 0
                while (i < cnt) {
                    val p = buf[i]
                    buf[i] = (0xFF shl 24) or
                        (lut[(p ushr 16) and 0xFF] shl 16) or
                        (lut[(p ushr 8) and 0xFF] shl 8) or
                        lut[p and 0xFF]
                    i++
                }
                working.setPixels(buf, 0, w, 0, y, w, sh)
                y += sh
            }
        }
        return working
    }

    fun applyFreeCloudToBitmap(
        source: Bitmap,
        level: Int,
        cloudEndpointUrl: String,
        cloudApiKey: String
    ): Pair<Bitmap, String> {
        val cloudAlpha = if (level >= 3) 1.0f else 0.80f
        val (cloudBmp, statusMsg) = tryCloudSuperRes(source, cloudEndpointUrl, cloudApiKey, cloudAlpha)
        return if (cloudBmp != null) {
            if (cloudBmp !== source && !source.isRecycled) source.recycle()
            cloudBmp to statusMsg
        } else {
            source to statusMsg
        }
    }

    fun testCloudConnection(endpointUrl: String, apiKey: String): String {
        val tiny = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888)
        tiny.eraseColor(android.graphics.Color.rgb(90, 120, 150))
        return try {
            val (bmp, msg) = tryCloudSuperRes(tiny, endpointUrl, apiKey, 1.0f)
            if (bmp != null && !bmp.isRecycled) bmp.recycle()
            msg
        } finally {
            if (!tiny.isRecycled) tiny.recycle()
        }
    }

    private fun tryCloudSuperRes(
        source: Bitmap,
        endpointUrl: String,
        apiKey: String,
        blendStrength: Float
    ): Pair<Bitmap?, String> {
        val cleanUrl = endpointUrl.trim()
        val cleanKey = apiKey.trim()
        if (cleanUrl.isBlank()) return null to "Cloud: configura un URL endpoint attivo nelle Impostazioni"

        val uploadBmp = scaleToMaxSide(source, 768)
        val baos = ByteArrayOutputStream()
        uploadBmp.compress(Bitmap.CompressFormat.JPEG, 92, baos)
        if (uploadBmp !== source && !uploadBmp.isRecycled) uploadBmp.recycle()
        val jpegBytes = baos.toByteArray()

        val first = postCloudPayload(
            urlStr = cleanUrl,
            apiKey = cleanKey,
            contentType = "image/jpeg",
            payload = jpegBytes
        )

        val response = if (first.code == 400 || first.code == 415) {
            val b64 = Base64.encodeToString(jpegBytes, Base64.NO_WRAP)
            val jsonBody = JSONObject().put("inputs", b64).toString().toByteArray(Charsets.UTF_8)
            postCloudPayload(
                urlStr = cleanUrl,
                apiKey = cleanKey,
                contentType = "application/json",
                payload = jsonBody
            )
        } else {
            first
        }

        if (response.exceptionMsg != null) {
            return null to "Cloud: ${response.exceptionMsg}"
        }

        if (response.code in 200..299 && response.body != null) {
            val srBmp = decodeCloudImageResponse(response.body)
                ?: return null to "Cloud: risposta non immagine (${extractErrorText(response.body)})"
            val scaledSr = Bitmap.createScaledBitmap(srBmp, source.width, source.height, true)
            srBmp.recycle()
            return if (blendStrength >= 0.95f) {
                scaledSr to "Cloud OK"
            } else {
                val base = source.copy(Bitmap.Config.ARGB_8888, true)
                val canvas = Canvas(base)
                val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG).apply {
                    alpha = (blendStrength * 255).toInt().coerceIn(80, 255)
                }
                canvas.drawBitmap(scaledSr, 0f, 0f, paint)
                scaledSr.recycle()
                base to "Cloud OK"
            }
        }

        val serverDetail = extractErrorText(response.body)
        val errHint = when (response.code) {
            401, 403 -> "Token non valido ($serverDetail)"
            402 -> "Quota esaurita ($serverDetail)"
            404 -> "Endpoint non trovato ($serverDetail)"
            503 -> "Server occupato ($serverDetail)"
            else -> if (serverDetail.isNotBlank()) "HTTP ${response.code}: $serverDetail" else "HTTP ${response.code}"
        }
        return null to "Cloud: $errHint"
    }

    private data class CloudHttpResponse(
        val code: Int,
        val body: ByteArray?,
        val exceptionMsg: String? = null
    )

    private fun postCloudPayload(
        urlStr: String,
        apiKey: String,
        contentType: String,
        payload: ByteArray
    ): CloudHttpResponse {
        return try {
            val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 8000
                readTimeout = 20000
                doOutput = true
                setRequestProperty("Content-Type", contentType)
                setRequestProperty("Accept", "image/png, image/jpeg, application/json")
                if (apiKey.isNotBlank()) {
                    val token = if (apiKey.startsWith("Bearer ")) apiKey else "Bearer $apiKey"
                    setRequestProperty("Authorization", token)
                }
            }
            conn.outputStream.use { it.write(payload) }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val bytes = stream?.use { it.readBytes() }
            CloudHttpResponse(code, bytes)
        } catch (t: Throwable) {
            CloudHttpResponse(-1, null, t.localizedMessage ?: "errore rete/timeout")
        }
    }

    private fun decodeCloudImageResponse(bytes: ByteArray): Bitmap? {
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size)?.let { return it }
        return try {
            val txt = String(bytes, Charsets.UTF_8).trim()
            if (txt.startsWith("{")) {
                val obj = JSONObject(txt)
                val b64 = obj.optString("image", obj.optString("output", ""))
                    .substringAfter("base64,")
                if (b64.isNotBlank()) {
                    val decoded = Base64.decode(b64, Base64.DEFAULT)
                    BitmapFactory.decodeByteArray(decoded, 0, decoded.size)
                } else null
            } else null
        } catch (_: Throwable) {
            null
        }
    }

    private fun extractErrorText(bytes: ByteArray?): String {
        if (bytes == null || bytes.isEmpty()) return ""
        return try {
            val raw = String(bytes, Charsets.UTF_8).trim()
            if (raw.startsWith("{")) {
                val obj = JSONObject(raw)
                val msg = obj.optString("error", obj.optString("message", raw))
                msg.replace("\n", " ").take(95)
            } else {
                raw.replace("\n", " ").take(95)
            }
        } catch (_: Throwable) {
            ""
        }
    }

    private fun cropOpticalCenterProportional(bmp: Bitmap, factor: Float): Bitmap {
        val f = factor.coerceIn(1.0f, 4.0f)
        val newW = (bmp.width / f).toInt().coerceAtLeast(160)
        val newH = (bmp.height / f).toInt().coerceAtLeast(160)
        val sx = (bmp.width - newW) / 2
        val sy = (bmp.height - newH) / 2
        val crop = Bitmap.createBitmap(bmp, sx, sy, newW, newH)
        val upscaled = Bitmap.createScaledBitmap(crop, bmp.width, bmp.height, true)
        crop.recycle()
        return upscaled
    }

    private fun scaleToMaxSide(bmp: Bitmap, maxSide: Int): Bitmap {
        val longest = max(bmp.width, bmp.height)
        if (longest <= maxSide) return bmp
        val scale = maxSide.toFloat() / longest.toFloat()
        return Bitmap.createScaledBitmap(
            bmp,
            (bmp.width * scale).toInt().coerceAtLeast(1),
            (bmp.height * scale).toInt().coerceAtLeast(1),
            true
        )
    }
}
