plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}
android {
    namespace = "pe.edu.unmsm.braillescan"
    compileSdk = 35
    defaultConfig {
        applicationId = "pe.edu.unmsm.braillescan.offline"
        minSdk = 28
        targetSdk = 35
        versionCode = 4
        versionName = "4.3.2"
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
}
dependencies {
    implementation("androidx.core:core:1.13.1")
}
dependencies {
    testImplementation("junit:junit:4.13.2")
}
dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.23.2")
}
android {
    androidResources { noCompress += "onnx" }
}
tasks.matching { it.name == "preBuild" }.configureEach {
    doFirst {
        val dir = file("src/main/assets/offline")
        for (name in listOf("models.json", "desarrollo_v43.onnx", "piloto_v41.onnx", "reserved_file_sha256.txt", "reserved_rgb_sha256.txt")) {
            check(dir.resolve(name).isFile) { "Faltan assets offline. Ejecuta exportar_modelos_offline.py (ver README)." }
        }
    }
}
