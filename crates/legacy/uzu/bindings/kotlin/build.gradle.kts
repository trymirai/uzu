plugins {
    kotlin("multiplatform") version "2.5.0"
    id("com.android.kotlin.multiplatform.library") version "9.5.3"
}

group = "com.trymirai"

// The Kotlin half of rustls-platform-verifier has to match the version of its crate that the engine links.
val rustlsPlatformVerifier = providers.fileContents(layout.projectDirectory.file("../../../../../Cargo.lock")).asText.map {
    val version = Regex("""name = "rustls-platform-verifier-android"\s+version = "([^"]+)"""").find(it)?.groupValues?.get(1)
        ?: error("rustls-platform-verifier-android is missing from Cargo.lock")
    "org.rustls:rustls-platform-verifier:$version"
}

kotlin {
    jvm()

    android {
        namespace = "com.trymirai.uzu"
        compileSdk = 37
        minSdk = 31

        withDeviceTestBuilder {
            sourceSetTreeName = "test"
        }.configure {
            instrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        }

        optimization {
            consumerKeepRules.apply {
                publish = true
                file("consumer-rules.pro")
            }
        }
    }

    sourceSets {
        commonMain {
            kotlin.srcDir("src/commonMain/generated")
            dependencies {
                api("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.11.0")
            }
        }
        jvmMain {
            resources.srcDir("src/jvmMain/natives")
            dependencies {
                implementation("net.java.dev.jna:jna:5.19.1")
            }
        }
        androidMain {
            dependencies {
                implementation("androidx.startup:startup-runtime:1.2.0")
                implementation("net.java.dev.jna:jna:5.19.1@aar")
                implementation(rustlsPlatformVerifier)
            }
        }
        commonTest {
            dependencies {
                implementation(kotlin("test"))
            }
        }
        jvmTest {
            dependencies {
                implementation("org.json:json:20260814")
            }
        }
        getByName("androidDeviceTest") {
            dependencies {
                implementation("androidx.test:runner:1.7.0")
            }
        }
    }
}

tasks.withType<Test>().configureEach {
    jvmArgs("--enable-native-access=ALL-UNNAMED")
    testLogging {
        showStandardStreams = true
    }
}

val examples = "com/trymirai/uzu/examples/**"

tasks.named<Test>("jvmTest") {
    exclude(examples)
}

tasks.register<Test>("jvmExamples") {
    val testTask = tasks.named<Test>("jvmTest").get()
    testClassesDirs = testTask.testClassesDirs
    classpath = testTask.classpath
    include(examples)
}
