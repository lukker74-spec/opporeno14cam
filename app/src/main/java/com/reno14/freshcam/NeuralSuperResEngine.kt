package com.reno14.freshcam

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Paint
import android.os.SystemClock
import android.util.Base64
import android.util.Log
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
 * Motore AI Locale Full-Res v20 (ZERO ONNX "dipinto a olio", ZERO schiacciamento 16:9):
 * - Preserva SEMPRE al 100% le proporzioni esatte della foto (verticale 3:4 o orizzontale 4:3).
 * - Lavora a piena risoluzione senza mai ridurre l'immagine a 350px/640px.
 * - Combina:
 *   1. Fusione Multi-Frame di precisione (1px) su AI Media/Alta per ridurre il rumore reale.
 *   2. Denoise bilaterale selettivo solo sulle ombre scure (Y < 72).
 *   3. Local HDR Tone Mapping (apre ombre chiuse e recupera alte luci senza aloni).
 *   4. Clarity multi-scala + micro-nitidezza adattiva (solo luminanza, più decisa su Tele/Zoom).
 *   5. Vibrance intelligente protetta sugli incarnati.
 * - Cloud Gratuito opzionale (disattivo all'avvio) con aspect ratio rigidamente preservato.
 */
class NeuralSuperResEngine(@Suppress("UNUSED_PARAMETER") private val context: Context) {

    fun processBurst(
        frames: List<Bitmap>,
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

        // Ritaglio digitale proporzionale esatto (mantiene sempre lo stesso rapporto width/height!)
        val croppedFrames = if (digitalExtraZoom > 1.03f) {
            frames.map { cropOpticalCenterProportional(it, digitalExtraZoom) }
        } else {
            frames
        }

        val primaryFrame = croppedFrames.first()
        var working = if (profile == CameraProfile.NATURAL && abs(brightnessBoost) < 0.005f) {
            primaryFrame.copy(Bitmap.Config.ARGB_8888, true)
        } else {
            profile.applyToBitmap(
                source = primaryFrame,
                strength = profileIntensity,
                brightnessBoost = brightnessBoost
            )
        }

        val isTeleLens = activeLens == LensType.TELE_50MP || displayZoom >= 3.45f

        if (!aiPreset.isEnabled) {
            if (postSavePolish) {
                val toned = applySubtleFilmicCurve(working, strength = 0.22f)
                if (toned !== working) working.recycle()
                working = toned
            }
            if (croppedFrames !== frames) croppedFrames.forEach { if (!it.isRecycled) it.recycle() }
            return NeuralProcessResult(
                bitmap = working,
                modeApplied = if (isTeleLens) "Tele (AI Off)" else "Ottica Pura (AI Off)"
            )
        }

        val level = aiPreset.level
        var burstUsed = false

        // 1. Fusione Multi-Frame di base quando disponibili più scatti (Media/Alta)
        if (activeHardwareExtension == null && croppedFrames.size > 1) {
            try {
                val gradedExtras = croppedFrames.drop(1).map {
                    if (profile == CameraProfile.NATURAL && abs(brightnessBoost) < 0.005f) {
                        it.copy(Bitmap.Config.ARGB_8888, false)
                    } else {
                        profile.applyToBitmap(it, strength = profileIntensity, brightnessBoost = brightnessBoost)
                    }
                }
                val merged = alignAndMergeBurstFast(working, gradedExtras)
                gradedExtras.forEach { if (!it.isRecycled) it.recycle() }
                if (merged !== working) {
                    working.recycle()
                    working = merged
                    burstUsed = true
                }
            } catch (t: Throwable) {
                Log.e("PhotoEngine", "Burst fallback", t)
            }
        }
        if (croppedFrames !== frames) croppedFrames.forEach { if (!it.isRecycled) it.recycle() }

        val parts = mutableListOf<String>()
        if (activeHardwareExtension != null) parts.add(activeHardwareExtension)
        if (burstUsed) parts.add("MF ${frames.size}x")

        if (!aiPreset.isCloud) {
            val isZoomed = displayZoom >= 6.5f
            val enhanced = enhanceFullResPhoto(
                source = working,
                level = level,
                isTele = isTeleLens,
                isHighZoom = isZoomed
            )
            if (enhanced !== working && !working.isRecycled) working.recycle()
            working = enhanced
            val secStr = String.format(Locale.US, "%.1fs", (SystemClock.elapsedRealtime() - t0) / 1000.0)
            parts.add("AI Locale ${aiPreset.shortBadge.removePrefix("AI ")} ($secStr)")
        } else {
            val cloudAlpha = if (level >= 3) 1.0f else 0.78f
            val (cloudBmp, statusMsg) = tryFreeCloudSuperRes(
                source = working,
                endpointUrl = cloudEndpointUrl,
                apiKey = cloudApiKey,
                blendStrength = cloudAlpha
            )
            if (cloudBmp != null) {
                if (cloudBmp !== working && !working.isRecycled) working.recycle()
                working = cloudBmp
            }
            parts.add(statusMsg)
        }

        if (postSavePolish) {
            val toned = try { applySubtleFilmicCurve(working, strength = 0.22f) } catch (_: Throwable) { working }
            if (toned !== working && !working.isRecycled) working.recycle()
            working = toned
        }

        return NeuralProcessResult(
            bitmap = working,
            modeApplied = parts.joinToString(" · ")
        )
    }

    /**
     * Motore Fotografico Full-Res v20:
     * Lavora esattamente su (w, h) nativi della foto — impossibile deformare o impastare i dettagli.
     */
    private fun enhanceFullResPhoto(
        source: Bitmap,
        level: Int,
        isTele: Boolean,
        isHighZoom: Boolean
    ): Bitmap {
        val w = source.width
        val h = source.height
        val total = w * h
        val src = IntArray(total)
        val dst = IntArray(total)
        source.getPixels(src, 0, w, 0, 0, w, h)

        val illumSmallW = max(8, w / 28)
        val illumSmallH = max(8, h / 28)
        val illumTiny = Bitmap.createScaledBitmap(source, illumSmallW, illumSmallH, true)
        val illumFull = Bitmap.createScaledBitmap(illumTiny, w, h, true)
        illumTiny.recycle()
        val illumPx = IntArray(total)
        illumFull.getPixels(illumPx, 0, w, 0, 0, w, h)
        illumFull.recycle()

        val medSmallW = max(16, w / 6)
        val medSmallH = max(16, h / 6)
        val medTiny = Bitmap.createScaledBitmap(source, medSmallW, medSmallH, true)
        val medFull = Bitmap.createScaledBitmap(medTiny, w, h, true)
        medTiny.recycle()
        val medPx = IntArray(total)
        medFull.getPixels(medPx, 0, w, 0, 0, w, h)
        medFull.recycle()

        val shadowLiftStrength = when (level) {
            1 -> 0.22f
            2 -> 0.36f
            else -> 0.50f
        }
        val highlightRecover = when (level) {
            1 -> 0.14f
            2 -> 0.24f
            else -> 0.34f
        }
        val zoomClarityBonus = if (isHighZoom) 0.14f else if (isTele) 0.06f else 0.0f
        val clarityGain = when (level) {
            1 -> 0.16f + zoomClarityBonus
            2 -> 0.26f + zoomClarityBonus
            else -> 0.36f + zoomClarityBonus
        }
        val zoomSharpBonus = if (isHighZoom) 0.18f else if (isTele) 0.08f else 0.0f
        val fineSharpGain = when (level) {
            1 -> 0.28f + zoomSharpBonus
            2 -> 0.42f + zoomSharpBonus
            else -> 0.56f + zoomSharpBonus
        }
        val vibranceBoost = when (level) {
            1 -> 0.10f
            2 -> 0.18f
            else -> 0.24f
        }
        val contrastCurve = when (level) {
            1 -> 0.040f
            2 -> 0.065f
            else -> 0.090f
        }
        val noiseGate = if (isHighZoom) 4.2f else if (isTele) 3.6f else 3.2f

        val sCurveDelta = FloatArray(256) { v ->
            val n = v / 255f
            -contrastCurve * sin(2.0 * Math.PI * n).toFloat() * 255f
        }

        for (y in 1 until h - 1) {
            val row = y * w
            for (x in 1 until w - 1) {
                val idx = row + x
                val c = src[idx]
                var r = (c ushr 16) and 0xFF
                var g = (c ushr 8) and 0xFF
                var b = c and 0xFF

                val yC = 0.299f * r + 0.587f * g + 0.114f * b

                // 1. Denoise bilaterale mirato alle ombre scure (Y < 72) prima dell'HDR
                if (yC < 72f) {
                    val neighbors = intArrayOf(
                        src[idx - w], src[idx + w], src[idx - 1], src[idx + 1],
                        src[idx - w - 1], src[idx + w + 1]
                    )
                    var sr = r * 2
                    var sg = g * 2
                    var sb = b * 2
                    var sw = 2
                    val thresh = 14
                    for (nb in neighbors) {
                        val nr = (nb ushr 16) and 0xFF
                        val ng = (nb ushr 8) and 0xFF
                        val nbv = nb and 0xFF
                        val yn = (77 * nr + 150 * ng + 29 * nbv) shr 8
                        if (abs(yC.toInt() - yn) <= thresh) {
                            sr += nr
                            sg += ng
                            sb += nbv
                            sw++
                        }
                    }
                    val denoiseBlend = ((72f - yC) / 56f).coerceIn(0f, 0.72f)
                    r = (r + (sr / sw - r) * denoiseBlend).toInt()
                    g = (g + (sg / sw - g) * denoiseBlend).toInt()
                    b = (b + (sb / sw - b) * denoiseBlend).toInt()
                }

                val yClean = 0.299f * r + 0.587f * g + 0.114f * b

                // 2. Local HDR Tone Mapping (ombre + alte luci)
                val ic = illumPx[idx]
                val yIllum = 0.299f * ((ic ushr 16) and 0xFF) + 0.587f * ((ic ushr 8) and 0xFF) + 0.114f * (ic and 0xFF)

                val shadowMask = ((116f - yIllum) / 116f).coerceIn(0f, 1f)
                val blackAnchor = (yClean / 28f).coerceIn(0f, 1f)
                val hdrShadowDelta = shadowMask * shadowMask * blackAnchor * shadowLiftStrength * 48f

                val hiMask = ((yIllum - 174f) / 81f).coerceIn(0f, 1f)
                val hdrHiDelta = -hiMask * hiMask * highlightRecover * 40f

                // 3. Clarity a media scala
                val mc = medPx[idx]
                val yMed = 0.299f * ((mc ushr 16) and 0xFF) + 0.587f * ((mc ushr 8) and 0xFF) + 0.114f * (mc and 0xFF)
                val medDetail = (yClean - yMed).coerceIn(-22f, 22f)

                // 4. Micro-nitidezza fine (solo su zone ben esposte, zero grana nelle ombre)
                var fineDetail = 0f
                if (yClean > 66f) {
                    val pN = src[idx - w]
                    val pS = src[idx + w]
                    val pE = src[idx + 1]
                    val pW = src[idx - 1]
                    val yN = 0.299f * ((pN ushr 16) and 0xFF) + 0.587f * ((pN ushr 8) and 0xFF) + 0.114f * (pN and 0xFF)
                    val yS = 0.299f * ((pS ushr 16) and 0xFF) + 0.587f * ((pS ushr 8) and 0xFF) + 0.114f * (pS and 0xFF)
                    val yE = 0.299f * ((pE ushr 16) and 0xFF) + 0.587f * ((pE ushr 8) and 0xFF) + 0.114f * (pE and 0xFF)
                    val yW = 0.299f * ((pW ushr 16) and 0xFF) + 0.587f * ((pW ushr 8) and 0xFF) + 0.114f * (pW and 0xFF)

                    val d = yClean - (yN + yS + yE + yW) * 0.25f
                    val absD = abs(d)
                    if (absD > noiseGate) {
                        val sign = if (d >= 0f) 1f else -1f
                        val ramp = ((yClean - 66f) / 36f).coerceIn(0f, 1f)
                        val hiGuard = if (yClean > 225f) ((255f - yClean) / 30f).coerceIn(0.15f, 1f) else 1f
                        fineDetail = sign * (absD - noiseGate).coerceAtMost(20f) * fineSharpGain * ramp * hiGuard
                    }
                }

                val clarityGuard = if (yClean < 58f) (yClean / 58f) else if (yClean > 230f) ((255f - yClean) / 25f).coerceIn(0.2f, 1f) else 1f
                val sDelta = sCurveDelta[yClean.toInt().coerceIn(0, 255)]
                val totalLumaDelta = hdrShadowDelta + hdrHiDelta + sDelta + (medDetail * clarityGain * clarityGuard) + fineDetail

                var fr = (r + totalLumaDelta).coerceIn(0f, 255f)
                var fg = (g + totalLumaDelta).coerceIn(0f, 255f)
                var fb = (b + totalLumaDelta).coerceIn(0f, 255f)

                // 5. Vibrance intelligente (protegge incarnati e colori già saturi)
                val maxCh = max(fr, max(fg, fb))
                val minCh = min(fr, min(fg, fb))
                val sat = if (maxCh > 1f) (maxCh - minCh) / maxCh else 0f
                val avg = (fr + fg + fb) * 0.3333f
                val isSkinLike = fr > fg && fg > fb && (fr - fb) > 15f && (fr - fg) < 70f
                val effVibrance = vibranceBoost * (1f - sat) * (if (isSkinLike) 0.45f else 1.0f)
                fr = (avg + (fr - avg) * (1f + effVibrance)).coerceIn(0f, 255f)
                fg = (avg + (fg - avg) * (1f + effVibrance)).coerceIn(0f, 255f)
                fb = (avg + (fb - avg) * (1f + effVibrance)).coerceIn(0f, 255f)

                dst[idx] = (0xFF shl 24) or (fr.toInt() shl 16) or (fg.toInt() shl 8) or fb.toInt()
            }
        }

        for (x in 0 until w) {
            dst[x] = src[x]
            dst[(h - 1) * w + x] = src[(h - 1) * w + x]
        }
        for (y in 0 until h) {
            dst[y * w] = src[y * w]
            dst[y * w + (w - 1)] = src[y * w + (w - 1)]
        }

        val out = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        out.setPixels(dst, 0, w, 0, 0, w, h)
        return out
    }

    fun applyFreeCloudToBitmap(
        source: Bitmap,
        level: Int,
        cloudEndpointUrl: String,
        cloudApiKey: String
    ): Pair<Bitmap, String> {
        val cloudAlpha = if (level >= 3) 1.0f else 0.78f
        val (cloudBmp, statusMsg) = tryFreeCloudSuperRes(source, cloudEndpointUrl, cloudApiKey, cloudAlpha)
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
            val (bmp, msg) = tryFreeCloudSuperRes(tiny, endpointUrl, apiKey, 1.0f)
            if (bmp != null && !bmp.isRecycled) bmp.recycle()
            msg
        } finally {
            if (!tiny.isRecycled) tiny.recycle()
        }
    }

    private fun tryFreeCloudSuperRes(
        source: Bitmap,
        endpointUrl: String,
        apiKey: String,
        blendStrength: Float
    ): Pair<Bitmap?, String> {
        val cleanUrl = endpointUrl.trim()
        val cleanKey = apiKey.trim()
        if (cleanUrl.isBlank()) return null to "Cloud: URL mancante nelle Impostazioni"
        if (cleanUrl.contains("huggingface.co") && cleanKey.isBlank()) {
            return null to "Cloud: inserisci Token HF (hf_...)"
        }

        val uploadBmp = scaleToMaxSide(source, 768)
        val baos = ByteArrayOutputStream()
        uploadBmp.compress(Bitmap.CompressFormat.JPEG, 92, baos)
        if (uploadBmp !== source && !uploadBmp.isRecycled) uploadBmp.recycle()
        val jpegBytes = baos.toByteArray()

        // 1. Primo tentativo: invio binario diretto image/jpeg
        val first = postCloudPayload(
            urlStr = cleanUrl,
            apiKey = cleanKey,
            contentType = "image/jpeg",
            payload = jpegBytes
        )

        // 2. Se il server risponde HTTP 400 o 415 (es. router HF che richiede JSON base64), ritenta subito in JSON!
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
            val targetW = source.width
            val targetH = source.height
            val scaledSr = Bitmap.createScaledBitmap(srBmp, targetW, targetH, true)
            srBmp.recycle()
            return if (blendStrength >= 0.95f) {
                scaledSr to "Cloud Gratis OK"
            } else {
                val base = source.copy(Bitmap.Config.ARGB_8888, true)
                val canvas = Canvas(base)
                val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG).apply {
                    alpha = (blendStrength * 255).toInt().coerceIn(80, 255)
                }
                canvas.drawBitmap(scaledSr, 0f, 0f, paint)
                scaledSr.recycle()
                base to "Cloud Gratis OK"
            }
        }

        val serverDetail = extractErrorText(response.body)
        val errHint = when (response.code) {
            401, 403 -> "Token non valido ($serverDetail)"
            402 -> "Quota gratuita esaurita ($serverDetail)"
            404 -> "Modello/URL non trovato ($serverDetail)"
            503 -> "Server in avvio, riprova ($serverDetail)"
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
                connectTimeout = 10000
                readTimeout = 30000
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

    private fun alignAndMergeBurstFast(base: Bitmap, extras: List<Bitmap>): Bitmap {
        val w = base.width
        val h = base.height
        if (w < 64 || h < 64) return base
        val total = w * h
        val basePx = IntArray(total)
        base.getPixels(basePx, 0, w, 0, 0, w, h)

        val accR = IntArray(total)
        val accG = IntArray(total)
        val accB = IntArray(total)
        val accW = ByteArray(total)

        for (i in 0 until total) {
            val c = basePx[i]
            val r = (c ushr 16) and 0xFF
            val g = (c ushr 8) and 0xFF
            val b = c and 0xFF
            val yC = (77 * r + 150 * g + 29 * b) shr 8
            val initW = if (yC < 95) 1 else 2
            accR[i] = r * initW
            accG[i] = g * initW
            accB[i] = b * initW
            accW[i] = initW.toByte()
        }

        val margin = 12
        val patchSize = min(128, min(w, h) / 4).coerceAtMost(min(w, h) - margin * 2 - 4)
        if (patchSize < 24) return base
        val cx = (w - patchSize) / 2
        val cy = (h - patchSize) / 2
        val extPx = IntArray(total)
        var mergedAny = false

        fun computeSad(dx: Int, dy: Int, step: Int): Pair<Long, Int> {
            var sad = 0L
            var cnt = 0
            var py = 0
            while (py < patchSize) {
                val rowBase = (cy + py) * w
                val rowExt = (cy + py + dy) * w
                var px = 0
                while (px < patchSize) {
                    val bVal = basePx[rowBase + cx + px]
                    val eVal = extPx[rowExt + cx + px + dx]
                    sad += abs(((bVal ushr 8) and 0xFF) - ((eVal ushr 8) and 0xFF))
                    cnt++
                    px += step
                }
                py += step
            }
            return sad to cnt
        }

        for (extra in extras) {
            if (extra.width != w || extra.height != h) continue
            extra.getPixels(extPx, 0, w, 0, 0, w, h)

            var bestDx = 0
            var bestDy = 0
            var bestSad = Long.MAX_VALUE
            var samples = 0

            for (dy in -8..8 step 2) {
                for (dx in -8..8 step 2) {
                    val (sad, cnt) = computeSad(dx, dy, 4)
                    if (sad < bestSad) {
                        bestSad = sad
                        bestDx = dx
                        bestDy = dy
                        samples = cnt
                    }
                }
            }

            val coarseDx = bestDx
            val coarseDy = bestDy
            bestSad = Long.MAX_VALUE
            for (dy in (coarseDy - 1)..(coarseDy + 1)) {
                for (dx in (coarseDx - 1)..(coarseDx + 1)) {
                    if (abs(dx) > 10 || abs(dy) > 10) continue
                    val (sad, cnt) = computeSad(dx, dy, 3)
                    if (sad < bestSad) {
                        bestSad = sad
                        bestDx = dx
                        bestDy = dy
                        samples = cnt
                    }
                }
            }

            if (samples == 0 || (bestSad / samples) > 14) continue
            mergedAny = true

            for (y in margin until h - margin) {
                val rowB = y * w
                val rowE = (y + bestDy) * w
                for (x in margin until w - margin) {
                    val idxB = rowB + x
                    val idxE = rowE + (x + bestDx)
                    val bp = basePx[idxB]
                    val ep = extPx[idxE]

                    val br = (bp ushr 16) and 0xFF
                    val bg = (bp ushr 8) and 0xFF
                    val bb = bp and 0xFF

                    val er = (ep ushr 16) and 0xFF
                    val eg = (ep ushr 8) and 0xFF
                    val eb = ep and 0xFF

                    val yB = (77 * br + 150 * bg + 29 * bb) shr 8
                    val diffLimit = if (yB < 95) 17 else 12
                    if ((abs(br - er) + abs(bg - eg) + abs(bb - eb)) / 3 < diffLimit) {
                        accR[idxB] += er
                        accG[idxB] += eg
                        accB[idxB] += eb
                        accW[idxB] = (accW[idxB] + 1).toByte()
                    }
                }
            }
        }

        if (!mergedAny) return base

        for (i in basePx.indices) {
            val weight = accW[i].toInt() and 0xFF
            val r = (accR[i] / weight).coerceIn(0, 255)
            val g = (accG[i] / weight).coerceIn(0, 255)
            val b = (accB[i] / weight).coerceIn(0, 255)
            basePx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }

        val out = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        out.setPixels(basePx, 0, w, 0, 0, w, h)
        return out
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

    private fun applySubtleFilmicCurve(bitmap: Bitmap, strength: Float): Bitmap {
        val w = bitmap.width
        val h = bitmap.height
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)

        val curve = 0.020 * strength
        val lut = IntArray(256)
        for (v in 0..255) {
            val norm = v / 255.0
            val sCurve = norm - curve * sin(2.0 * Math.PI * norm)
            val safe = if (sCurve > 0.89) 0.89 + (sCurve - 0.89) * 0.88 else sCurve
            lut[v] = (safe * 255.0).toInt().coerceIn(0, 255)
        }
        for (i in pixels.indices) {
            val p = pixels[i]
            pixels[i] = (0xFF shl 24) or
                (lut[(p ushr 16) and 0xFF] shl 16) or
                (lut[(p ushr 8) and 0xFF] shl 8) or
                lut[p and 0xFF]
        }
        val out = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        out.setPixels(pixels, 0, w, 0, 0, w, h)
        return out
    }
}
