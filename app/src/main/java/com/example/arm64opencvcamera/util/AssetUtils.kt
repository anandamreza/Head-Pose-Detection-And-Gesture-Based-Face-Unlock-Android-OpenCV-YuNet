package com.example.arm64opencvcamera

import android.content.Context
import java.io.File
import java.io.FileOutputStream

object AssetUtils {
    fun copyAssetToCacheIfNeeded(context: Context, assetName: String): String {
        val outFile = File(context.cacheDir, assetName)
        if (outFile.exists() && outFile.length() > 0) {
            return outFile.absolutePath
        }
        context.assets.open(assetName).use { input ->
            FileOutputStream(outFile).use { output ->
                input.copyTo(output)
            }
        }
        return outFile.absolutePath
    }
}