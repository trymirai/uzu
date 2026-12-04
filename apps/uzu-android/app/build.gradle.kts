import org.gradle.internal.os.OperatingSystem
import java.io.ByteArrayOutputStream

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
    id("org.jetbrains.kotlin.plugin.serialization")
}

val workspaceRoot = rootProject.projectDir.parentFile.parentFile
val generatedKotlinDir = layout.buildDirectory.dir("generated/source/uniffi/main/kotlin")
val jniLibsDir = layout.buildDirectory.dir("generated/jniLibs")

android {
    namespace = "com.mirai.tech.chat"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.mirai.tech.chat"
        minSdk = 29
        targetSdk = 36
        versionCode = 1
        versionName = "0.7.6"

        ndk {
            abiFilters += "arm64-v8a"
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_21
        targetCompatibility = JavaVersion.VERSION_21
    }

    kotlinOptions {
        jvmTarget = "21"
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    sourceSets["main"].java.srcDir(generatedKotlinDir)
    sourceSets["main"].jniLibs.srcDir(jniLibsDir)

    packaging {
        jniLibs {
            useLegacyPackaging = false
        }
    }
}

val buildUzuFfi by tasks.registering {
    group = "rust"
    description = "Compile uzu-app-ffi for arm64-v8a (Vulkan 1.3 + CPU) and generate Kotlin UniFFI bindings"

    outputs.dir(generatedKotlinDir)
    outputs.dir(jniLibsDir)

    doLast {
        val os = OperatingSystem.current()
        val hostLibExt = when {
            os.isMacOsX -> "dylib"
            os.isWindows -> "dll"
            else -> "so"
        }
        val hostLibPrefix = if (os.isWindows) "" else "lib"
        val ffiFeatures = (findProperty("uzu.ffiFeatures") as String?) ?: "vulkan,cpu"
        val skipRustBuild = (findProperty("uzu.skipRustBuild") as String?) == "true"

        if (!skipRustBuild) {
            exec {
                workingDir = workspaceRoot
                val existingFlags = System.getenv("RUSTFLAGS")?.takeIf { it.isNotBlank() }
                val pageAlignFlag = "-C link-arg=-Wl,-z,max-page-size=16384"
                environment(
                    "RUSTFLAGS",
                    listOfNotNull(existingFlags, pageAlignFlag).joinToString(" ")
                )
                commandLine(
                    "cargo", "build", "--release",
                    "-p", "uzu-app-ffi",
                    "--target", "aarch64-linux-android",
                    "--no-default-features",
                    "--features", ffiFeatures
                )
            }
            val androidSo = workspaceRoot.resolve("target/aarch64-linux-android/release/libuzu_app_ffi.so")
            val destDir = jniLibsDir.get().asFile.resolve("arm64-v8a")
            destDir.mkdirs()
            androidSo.copyTo(destDir.resolve("libuzu_app_ffi.so"), overwrite = true)
        }

        // Build host cdylib only to extract UniFFI metadata for bindgen.
        exec {
            workingDir = workspaceRoot
            commandLine(
                "cargo", "build", "--release",
                "-p", "uzu-app-ffi",
                "--no-default-features",
                "--features", "cpu"
            )
        }
        val hostCdylib = workspaceRoot.resolve("target/release/${hostLibPrefix}uzu_app_ffi.$hostLibExt")
        val outDir = generatedKotlinDir.get().asFile
        outDir.mkdirs()

        val outputBuffer = ByteArrayOutputStream()
        exec {
            workingDir = workspaceRoot
            commandLine(
                "cargo", "run",
                "-p", "uzu-app-ffi",
                "--features", "bindgen-cli",
                "--bin", "uniffi-bindgen",
                "--",
                "kotlin",
                hostCdylib.absolutePath,
                outDir.absolutePath
            )
            standardOutput = outputBuffer
        }
    }
}

tasks.named("preBuild").configure {
    dependsOn(buildUzuFfi)
}

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2025.05.00")
    implementation(composeBom)

    implementation("androidx.core:core-ktx:1.16.0")
    implementation("androidx.activity:activity-compose:1.10.1")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.9.0")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.9.0")
    implementation("androidx.lifecycle:lifecycle-process:2.9.0")

    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3:1.4.0-alpha14")
    implementation("androidx.compose.material3:material3-window-size-class")
    implementation("androidx.compose.animation:animation")

    implementation("androidx.work:work-runtime-ktx:2.10.1")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.8.1")
    implementation("net.java.dev.jna:jna:5.17.0@aar")

    debugImplementation("androidx.compose.ui:ui-tooling")
}
