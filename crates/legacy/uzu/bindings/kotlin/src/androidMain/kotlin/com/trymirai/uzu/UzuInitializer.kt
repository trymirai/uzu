package com.trymirai.uzu

import android.content.Context
import androidx.startup.Initializer

internal class UzuInitializer : Initializer<Unit> {
    override fun create(context: Context) {
        System.loadLibrary("uzu")
        // Models live under the no-backup directory so they stay out of cloud backups.
        nativeInitialize(context, context.noBackupFilesDir.absolutePath)
    }

    override fun dependencies(): List<Class<out Initializer<*>>> = emptyList()

    private external fun nativeInitialize(context: Context, homePath: String)
}
