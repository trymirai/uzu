package com.mirai.tech.chat

import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.Context
import android.content.pm.ServiceInfo
import androidx.core.app.NotificationCompat
import androidx.work.CoroutineWorker
import androidx.work.ExistingWorkPolicy
import androidx.work.ForegroundInfo
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.OutOfQuotaPolicy
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import androidx.work.workDataOf
import kotlinx.coroutines.delay
import uniffi.uzu_app_ffi.FfiAppCore
import uniffi.uzu_app_ffi.FfiDownloadCommand
import uniffi.uzu_app_ffi.FfiDownloadPhase
import uniffi.uzu_app_ffi.FfiModelScope

class ModelDownloadWorker(
    appContext: Context,
    params: WorkerParameters
) : CoroutineWorker(appContext, params) {

    override suspend fun doWork(): Result {
        val repoId = inputData.getString(KEY_REPO_ID) ?: return Result.failure()
        setForeground(createForegroundInfo(repoId, 0))

        val cacheDir = applicationContext.noBackupFilesDir.resolve("mirai").absolutePath
        val dataDir = applicationContext.filesDir.resolve("mirai").absolutePath
        val core = FfiAppCore.openWithPaths(
            cacheDir = cacheDir,
            dataDir = dataDir,
            localModelDir = null,
            localOnly = false,
            bundledCliAvailable = false
        )
        core.downloadCommand(reference = repoId, command = FfiDownloadCommand.RESUME)

        while (!isStopped) {
            val catalog = core.catalogView(scope = FfiModelScope.ALL)
            val row = catalog.rows.firstOrNull { it.repoId == repoId || it.identifier == repoId }
                ?: break
            when (row.downloadPhase) {
                FfiDownloadPhase.DOWNLOADED -> return Result.success()
                FfiDownloadPhase.PAUSED,
                FfiDownloadPhase.ERROR -> return Result.failure()
                else -> {
                    val pct = if (row.totalBytes > 0uL) {
                        ((row.downloadedBytes * 100uL) / row.totalBytes).toInt().coerceIn(0, 100)
                    } else {
                        0
                    }
                    setForeground(createForegroundInfo(row.shortName, pct))
                    delay(500)
                }
            }
        }
        return Result.retry()
    }

    private fun createForegroundInfo(modelName: String, progressPercent: Int): ForegroundInfo {
        val manager = applicationContext.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val channel = NotificationChannel(
            CHANNEL_ID,
            applicationContext.getString(R.string.download_channel_name),
            NotificationManager.IMPORTANCE_LOW
        )
        manager.createNotificationChannel(channel)

        val notification = NotificationCompat.Builder(applicationContext, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.stat_sys_download)
            .setContentTitle(applicationContext.getString(R.string.download_notification_title))
            .setContentText(modelName)
            .setOngoing(true)
            .setProgress(100, progressPercent, progressPercent == 0)
            .build()

        return ForegroundInfo(
            NOTIFICATION_ID,
            notification,
            ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
        )
    }

    companion object {
        private const val CHANNEL_ID = "uzu_model_downloads"
        private const val NOTIFICATION_ID = 7001
        private const val KEY_REPO_ID = "repo_id"

        fun enqueue(context: Context, repoId: String) {
            val request = OneTimeWorkRequestBuilder<ModelDownloadWorker>()
                .setInputData(workDataOf(KEY_REPO_ID to repoId))
                .setExpedited(OutOfQuotaPolicy.RUN_AS_NON_EXPEDITED_WORK_REQUEST)
                .build()
            WorkManager.getInstance(context)
                .enqueueUniqueWork("download-$repoId", ExistingWorkPolicy.KEEP, request)
        }
    }
}
