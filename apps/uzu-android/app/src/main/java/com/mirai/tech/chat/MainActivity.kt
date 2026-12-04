package com.mirai.tech.chat

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.lifecycle.ProcessLifecycleOwner

class MainActivity : ComponentActivity() {
    private val viewModel: UzuViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        ProcessLifecycleOwner.get().lifecycle.addObserver(viewModel)

        setContent {
            val systemDark = isSystemInDarkTheme()
            LaunchedEffect(Unit) {
                viewModel.initialize(systemDark)
            }
            LaunchedEffect(systemDark) {
                viewModel.onSystemDarkChanged(systemDark)
            }

            val uiState by viewModel.uiState.collectAsState()
            UzuTheme(palette = uiState.palette) {
                UzuRootScreen(state = uiState, viewModel = viewModel)
            }
        }
    }
}
