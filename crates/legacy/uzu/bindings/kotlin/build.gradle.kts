plugins {
    kotlin("multiplatform") version "2.4.21"
}

group = "com.trymirai"

kotlin {
    jvm()

    sourceSets {
        commonMain {
            kotlin.srcDir("src/commonMain/generated")
            dependencies {
                api("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.11.0")
                implementation("net.java.dev.jna:jna:5.19.1")
            }
        }
        jvmMain {
            resources.srcDir("src/jvmMain/natives")
        }
        jvmTest {
            dependencies {
                implementation(kotlin("test"))
                implementation("org.json:json:20260814")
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
