plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
}

android {
    namespace = "com.adas.s24"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.adas.s24"
        minSdk = 26
        targetSdk = 34
        versionCode = 4
        versionName = "3.0.1"

        // Galaxy S24 is arm64-v8a. Shipping a single ABI keeps the APK
        // small; the LiteRT GPU delegate ships arm64/x86_64 binaries.
        ndk {
            abiFilters += "arm64-v8a"
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
        debug {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        viewBinding = true
    }

    // Do not compress the .tflite model: the LiteRT Interpreter memory-maps
    // it straight out of the APK, which requires an uncompressed entry.
    androidResources {
        noCompress += "tflite"
    }

    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
            // Kotlin multiplatform metadata duplicated across AndroidX
            // jars (lifecycle-common and annotation both ship it); it is
            // not needed at runtime on Android (JVM).
            excludes += "nonJvmMain/**"
            excludes += "commonMain/**"
            excludes += "**/*.knm"
            excludes += "META-INF/kotlin-project-structure-metadata.json"
        }
    }
}

dependencies {
    // kotlin-stdlib-jdk7/jdk8 were merged into the main kotlin-stdlib in
    // Kotlin 1.4+; some transitive dependency still pulls in the old
    // 1.5.20 jdk7/jdk8 artifacts, whose classes duplicate kotlin-stdlib
    // 2.2.20 and break the dex merge ("Duplicate class"). Excluding them
    // is safe: the classes are already in kotlin-stdlib itself.
    configurations.all {
        exclude(group = "org.jetbrains.kotlin", module = "kotlin-stdlib-jdk7")
        exclude(group = "org.jetbrains.kotlin", module = "kotlin-stdlib-jdk8")
    }

    // AndroidX
    implementation(libs.appcompat)
    implementation(libs.core.ktx)
    implementation(libs.activity.ktx)
    implementation(libs.lifecycle.runtime.ktx)

    // CameraX 1.7.0 (camera2 implementation, lifecycle binding, PreviewView).
    implementation(libs.camerax.camera2)
    implementation(libs.camerax.lifecycle)
    implementation(libs.camerax.view)

    // LiteRT 1.4.2 — Interpreter API + GPU delegate (see README.md for
    // why 1.4.2 is pinned instead of the 2.x line).
    implementation(libs.litert)
    implementation(libs.litert.gpu)

    // OpenCV 4.12.0 from Maven Central (no manual .so / SDK import).
    implementation(libs.opencv)

    // Kotlin coroutines for the camera/inference background pipelines.
    implementation(libs.coroutines.android)
}
