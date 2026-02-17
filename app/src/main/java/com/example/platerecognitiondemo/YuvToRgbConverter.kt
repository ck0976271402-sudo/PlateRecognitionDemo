package com.example.platerecognitiondemo

import android.content.Context
import android.graphics.Bitmap
import android.media.Image
import android.renderscript.Allocation
import android.renderscript.Element
import android.renderscript.RenderScript
import android.renderscript.ScriptIntrinsicYuvToRGB
import android.renderscript.Type
import androidx.camera.core.ImageProxy

class YuvToRgbConverter(context: Context) {

    private val rs: RenderScript = RenderScript.create(context)
    private val yuvToRgbIntrinsic: ScriptIntrinsicYuvToRGB =
        ScriptIntrinsicYuvToRGB.create(rs, Element.U8_4(rs))

    private var yuvBuffer: ByteArray? = null
    private var inputAllocation: Allocation? = null
    private var outputAllocation: Allocation? = null

    /**
     * 定案：CameraX Analyzer 會給 ImageProxy
     * MainActivity 只要呼叫 yuvToRgb(imageProxy, bitmap) 即可
     */
    fun yuvToRgb(image: ImageProxy, output: Bitmap) {
        val mediaImage = image.image ?: return
        yuvToRgb(mediaImage, output)
    }

    /**
     * 原本的 Image 版本保留（內部共用）
     */
    private fun yuvToRgb(image: Image, output: Bitmap) {
        val yuvBytes = imageToNv21(image)

        if (yuvBuffer == null || yuvBuffer?.size != yuvBytes.size) {
            yuvBuffer = ByteArray(yuvBytes.size)
        }
        System.arraycopy(yuvBytes, 0, yuvBuffer!!, 0, yuvBytes.size)

        val yuvType = Type.Builder(rs, Element.U8(rs)).setX(yuvBuffer!!.size)
        if (inputAllocation == null || inputAllocation?.type?.x != yuvBuffer!!.size) {
            inputAllocation = Allocation.createTyped(rs, yuvType.create(), Allocation.USAGE_SCRIPT)
        }

        if (outputAllocation == null ||
            outputAllocation?.type?.x != output.width ||
            outputAllocation?.type?.y != output.height
        ) {
            outputAllocation = Allocation.createFromBitmap(rs, output)
        }

        inputAllocation!!.copyFrom(yuvBuffer)
        yuvToRgbIntrinsic.setInput(inputAllocation)
        yuvToRgbIntrinsic.forEach(outputAllocation)
        outputAllocation!!.copyTo(output)
    }

    private fun imageToNv21(image: Image): ByteArray {
        val width = image.width
        val height = image.height
        val ySize = width * height
        val uvSize = width * height / 2
        val out = ByteArray(ySize + uvSize)

        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]

        // Y
        val yBuffer = yPlane.buffer
        val yRowStride = yPlane.rowStride
        var outIndex = 0
        val yRow = ByteArray(yRowStride)
        for (row in 0 until height) {
            yBuffer.position(row * yRowStride)
            yBuffer.get(yRow, 0, yRowStride)
            System.arraycopy(yRow, 0, out, outIndex, width)
            outIndex += width
        }

        // VU (NV21)
        val uBuffer = uPlane.buffer
        val vBuffer = vPlane.buffer
        val uRowStride = uPlane.rowStride
        val vRowStride = vPlane.rowStride
        val uPixelStride = uPlane.pixelStride
        val vPixelStride = vPlane.pixelStride

        val chromaHeight = height / 2
        val chromaWidth = width / 2

        for (row in 0 until chromaHeight) {
            for (col in 0 until chromaWidth) {
                val uIndex = row * uRowStride + col * uPixelStride
                val vIndex = row * vRowStride + col * vPixelStride
                out[outIndex++] = vBuffer.get(vIndex) // V
                out[outIndex++] = uBuffer.get(uIndex) // U
            }
        }
        return out
    }
}
