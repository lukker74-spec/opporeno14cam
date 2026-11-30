package com.reno14.freshcam

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.util.Log
import org.tensorflow.lite.Interpreter
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Esecutore opzionale per modelli TFLite di super-risoluzione:
 * - real_esrgan_x4plus.tflite: ingresso [1, 128, 128, 3] FLOAT32 (0.0..1.0) -> uscita [1, 512, 512, 3] FLOAT32 (0.0..1.0).
 * - pl_f28b5.tflite: ingresso [1, 540, 960, 3] FLOAT32 (0..255) -> uscita [1, 1080, 1920, 3] FLOAT32 (0..255).
 */
class TfliteSuperResRunner(
    private val context: Context,
    private val esrganAsset: String = "real_esrgan_x4plus.tflite",
    private val edsrAsset: String = "pl_f28b5.tflite"
) {
    companion object {
        private const val TAG = "Reno14TfliteSR"
    }

    private data class LoadedModel(
        val assetName: String,
        val interpreter: Interpreter,
        val inH: Int,
        val inW: Int,
        val outH: Int,
        val outW: Int,
        val normalizeZeroToOne: Boolean,
        val isTiledX4: Boolean
    )

    @Volatile
    private var esrganModel: LoadedModel? = null

    @Volatile
    private var edsrModel: LoadedModel? = null

    @Volatile
    private var esrganLoadAttempted = false

    @Volatile
    private var edsrLoadAttempted = false

    @Volatile
    private var lastErrorSummary: String = ""

    private val lock = Any()

    fun getLastErrorSummary(): String = lastErrorSummary

    private fun tryMapAssetFile(name: String): MappedByteBuffer? {
        return try {
            context.assets.openFd(name).use { afd ->
                FileInputStream(afd.fileDescriptor).channel.use { ch ->
                    ch.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
                }
            }
        } catch (t: Throwable) {
            Log.w(TAG, "openFd/map non riuscito per $name: ${t.message}")
            null
        }
    }

    private fun tryMapViaCacheFile(name: String): MappedByteBuffer? {
        return try {
            val cacheDir = File(context.cacheDir, "tflite_models").apply { mkdirs() }
            val outFile = File(cacheDir, name)
            if (!outFile.exists() || outFile.length() < 64L) {
                context.assets.open(name).use { input ->
                    FileOutputStream(outFile).use { output ->
                        val buf = ByteArray(65536)
                        while (true) {
                            val n = input.read(buf)
                            if (n <= 0) break
                            output.write(buf, 0, n)
                        }
                        output.flush()
                    }
                }
            }
            if (!outFile.exists() || outFile.length() < 64L) return null
            FileInputStream(outFile).channel.use { ch ->
                ch.map(FileChannel.MapMode.READ_ONLY, 0L, outFile.length())
            }
        } catch (t: Throwable) {
            lastErrorSummary = "$name:${t.javaClass.simpleName}:${(t.message ?: "cache").take(40)}"
            Log.w(TAG, "Map via cache fallito per $name: ${t.message}")
            null
        }
    }

    private fun openInterpreterFromAssets(name: String): Interpreter? {
        val opts = Interpreter.Options().apply {
            numThreads = 2
        }
        val mapped = tryMapAssetFile(name) ?: tryMapViaCacheFile(name)
        if (mapped != null) {
            return try {
                Interpreter(mapped, opts)
            } catch (t: Throwable) {
                lastErrorSummary = "$name:${t.javaClass.simpleName}:${(t.message ?: "init").take(40)}"
                Log.w(TAG, "Interpreter(mapped) fallito per $name: ${t.message}")
                null
            }
        }
        if (lastErrorSummary.isBlank()) {
            lastErrorSummary = "$name:map_non_riuscito"
        }
        return null
    }

    private fun loadSpecificModel(assetName: String, forceTiledX4: Boolean): LoadedModel? {
        val interp = openInterpreterFromAssets(assetName) ?: return null
        return try {
            val inShape = interp.getInputTensor(0).shape()
            val outShape = interp.getOutputTensor(0).shape()
            val inH = if (inShape.size >= 3 && inShape[1] > 0) inShape[1] else if (forceTiledX4) 128 else 540
            val inW = if (inShape.size >= 3 && inShape[2] > 0) inShape[2] else if (forceTiledX4) 128 else 960
            val outH = if (outShape.size >= 3 && outShape[1] > 0) outShape[1] else inH * (if (forceTiledX4) 4 else 2)
            val outW = if (outShape.size >= 3 && outShape[2] > 0) outShape[2] else inW * (if (forceTiledX4) 4 else 2)

            val normZeroOne = forceTiledX4 || (inW == 128 && inH == 128) || assetName.contains("esrgan", ignoreCase = true)
            val tiledX4 = forceTiledX4 || (inW == 128 && inH == 128)

            LoadedModel(
                assetName = assetName,
                interpreter = interp,
                inH = inH,
                inW = inW,
                outH = outH,
                outW = outW,
                normalizeZeroToOne = normZeroOne,
                isTiledX4 = tiledX4
            )
        } catch (t: Throwable) {
            lastErrorSummary = "$assetName:${t.javaClass.simpleName}:${(t.message ?: "shape").take(40)}"
            try { interp.close() } catch (_: Throwable) {}
            null
        }
    }

    private fun ensureModelForPreset(preferEsrgan4x: Boolean): LoadedModel? {
        return synchronized(lock) {
            if (preferEsrgan4x) {
                esrganModel?.let { return@synchronized it }
                if (!esrganLoadAttempted) {
                    esrganLoadAttempted = true
                    esrganModel = loadSpecificModel(esrganAsset, forceTiledX4 = true)
                }
                esrganModel
            } else {
                edsrModel?.let { return@synchronized it }
                if (!edsrLoadAttempted) {
                    edsrLoadAttempted = true
                    edsrModel = loadSpecificModel(edsrAsset, forceTiledX4 = false)
                }
                edsrModel
            }
        }
    }

    private fun runSingleTile(model: LoadedModel, tileIn: Bitmap): Bitmap {
        val w = model.inW
        val h = model.inH
        val ow = model.outW
        val oh = model.outH
        val scaleFactor = if (model.normalizeZeroToOne) 1.0f / 255.0f else 1.0f
        val outScale = if (model.normalizeZeroToOne) 255.0f else 1.0f

        val pixels = IntArray(w * h)
        tileIn.getPixels(pixels, 0, w, 0, 0, w, h)

        val inBuf = ByteBuffer.allocateDirect(1 * h * w * 3 * 4).order(ByteOrder.nativeOrder())
        val fIn = inBuf.asFloatBuffer()
        var idx = 0
        for (p in pixels) {
            fIn.put(idx++, (((p ushr 16) and 0xFF) * scaleFactor))
            fIn.put(idx++, (((p ushr 8) and 0xFF) * scaleFactor))
            fIn.put(idx++, ((p and 0xFF) * scaleFactor))
        }
        inBuf.rewind()

        val outBuf = ByteBuffer.allocateDirect(1 * oh * ow * 3 * 4).order(ByteOrder.nativeOrder())
        model.interpreter.run(inBuf, outBuf)
        outBuf.rewind()

        val fOut = outBuf.asFloatBuffer()
        val total = ow * oh
        val outPx = IntArray(total)
        var oIdx = 0
        for (i in 0 until total) {
            val r = (fOut.get(oIdx++) * outScale).roundToInt().coerceIn(0, 255)
            val g = (fOut.get(oIdx++) * outScale).roundToInt().coerceIn(0, 255)
            val b = (fOut.get(oIdx++) * outScale).roundToInt().coerceIn(0, 255)
            outPx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }

        return Bitmap.createBitmap(ow, oh, Bitmap.Config.ARGB_8888).apply {
            setPixels(outPx, 0, ow, 0, 0, ow, oh)
        }
    }

    fun enhanceBitmap(
        source: Bitmap,
        preferEsrgan4x: Boolean,
        blendStrength: Float = 0.85f
    ): Pair<Bitmap?, String> {
        val model = ensureModelForPreset(preferEsrgan4x) ?: return null to ""
        return try {
            val srCanvasBmp: Bitmap = if (model.isTiledX4) {
                val grid = 3
                val outTotalW = model.outW * grid
                val outTotalH = model.outH * grid
                val stitched = Bitmap.createBitmap(outTotalW, outTotalH, Bitmap.Config.ARGB_8888)
                val canvas = Canvas(stitched)

                val srcW = source.width.coerceAtLeast(1)
                val srcH = source.height.coerceAtLeast(1)
                val cropSide = min(srcW, srcH)
                val baseX = ((srcW - cropSide) / 2).coerceAtLeast(0)
                val baseY = ((srcH - cropSide) / 2).coerceAtLeast(0)
                val cellSrc = max(1, cropSide / grid)

                for (gy in 0 until grid) {
                    for (gx in 0 until grid) {
                        val sx = (baseX + gx * cellSrc).coerceIn(0, max(0, srcW - 1))
                        val sy = (baseY + gy * cellSrc).coerceIn(0, max(0, srcH - 1))
                        val cw = min(cellSrc, srcW - sx).coerceAtLeast(1)
                        val ch = min(cellSrc, srcH - sy).coerceAtLeast(1)
                        val sub = Bitmap.createBitmap(source, sx, sy, cw, ch)
                        val tileIn = Bitmap.createScaledBitmap(sub, model.inW, model.inH, true)
                        if (sub !== source && !sub.isRecycled) sub.recycle()

                        val tileOut = runSingleTile(model, tileIn)
                        if (!tileIn.isRecycled) tileIn.recycle()

                        canvas.drawBitmap(tileOut, (gx * model.outW).toFloat(), (gy * model.outH).toFloat(), null)
                        if (!tileOut.isRecycled) tileOut.recycle()
                    }
                }
                stitched
            } else {
                val tileIn = prepareAspectCroppedBitmap(source, model.inW, model.inH)
                val tileOut = runSingleTile(model, tileIn)
                if (!tileIn.isRecycled) tileIn.recycle()
                tileOut
            }

            val targetW = max(source.width, srCanvasBmp.width)
            val targetH = max(source.height, srCanvasBmp.height)
            val scaledSr = if (srCanvasBmp.width == targetW && srCanvasBmp.height == targetH) {
                srCanvasBmp
            } else {
                Bitmap.createScaledBitmap(srCanvasBmp, targetW, targetH, true).also {
                    if (it !== srCanvasBmp && !srCanvasBmp.isRecycled) srCanvasBmp.recycle()
                }
            }

            val base = if (source.width == targetW && source.height == targetH) {
                source.copy(Bitmap.Config.ARGB_8888, true)
            } else {
                Bitmap.createScaledBitmap(source, targetW, targetH, true)
            }

            val finalBmp = if (blendStrength >= 0.99f) {
                if (!base.isRecycled) base.recycle()
                scaledSr
            } else {
                val totalPx = targetW * targetH
                val basePx = IntArray(totalPx)
                val srPx = IntArray(totalPx)
                base.getPixels(basePx, 0, targetW, 0, 0, targetW, targetH)
                scaledSr.getPixels(srPx, 0, targetW, 0, 0, targetW, targetH)
                if (!scaledSr.isRecycled) scaledSr.recycle()

                val alpha = blendStrength.coerceIn(0.1f, 1.0f)
                val inv = 1.0f - alpha
                for (i in 0 until totalPx) {
                    val bp = basePx[i]
                    val sp = srPx[i]
                    val r = (((bp ushr 16) and 0xFF) * inv + ((sp ushr 16) and 0xFF) * alpha).roundToInt().coerceIn(0, 255)
                    val g = (((bp ushr 8) and 0xFF) * inv + ((sp ushr 8) and 0xFF) * alpha).roundToInt().coerceIn(0, 255)
                    val b = ((bp and 0xFF) * inv + (sp and 0xFF) * alpha).roundToInt().coerceIn(0, 255)
                    basePx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                }
                base.setPixels(basePx, 0, targetW, 0, 0, targetW, targetH)
                base
            }

            val badge = if (model.isTiledX4) "Real-ESRGAN 4x" else "TFLite EDSR 2x"
            finalBmp to badge
        } catch (t: Throwable) {
            lastErrorSummary = "${model.assetName}:${t.javaClass.simpleName}:${(t.message ?: "run").take(40)}"
            Log.e(TAG, "Errore inferenza TFLite su ${model.assetName}", t)
            null to ""
        }
    }

    private fun prepareAspectCroppedBitmap(source: Bitmap, targetW: Int, targetH: Int): Bitmap {
        val srcW = source.width.coerceAtLeast(1)
        val srcH = source.height.coerceAtLeast(1)
        val targetAspect = targetW.toFloat() / targetH.toFloat()
        val srcAspect = srcW.toFloat() / srcH.toFloat()

        var cropW = srcW
        var cropH = srcH
        if (srcAspect > targetAspect) {
            cropW = (srcH * targetAspect).roundToInt().coerceIn(1, srcW)
        } else if (srcAspect < targetAspect) {
            cropH = (srcW / targetAspect).roundToInt().coerceIn(1, srcH)
        }

        val sx = ((srcW - cropW) / 2).coerceAtLeast(0)
        val sy = ((srcH - cropH) / 2).coerceAtLeast(0)
        val cropped = if (cropW == srcW && cropH == srcH) {
            source
        } else {
            Bitmap.createBitmap(source, sx, sy, cropW, cropH)
        }

        val scaled = Bitmap.createScaledBitmap(cropped, targetW, targetH, true)
        if (cropped !== source && !cropped.isRecycled) {
            cropped.recycle()
        }
        return scaled
    }

    fun close() {
        synchronized(lock) {
            try {
                esrganModel?.interpreter?.close()
            } catch (_: Throwable) {
            } finally {
                esrganModel = null
            }
            try {
                edsrModel?.interpreter?.close()
            } catch (_: Throwable) {
            } finally {
                edsrModel = null
            }
        }
    }
}
