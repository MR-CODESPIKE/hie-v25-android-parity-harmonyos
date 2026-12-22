plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "ng.hie.app"
    compileSdk = 34

    defaultConfig {
        applicationId = "ng.hie.app"
        minSdk = 21
        targetSdk = 34
        versionCode = 1
        versionName = "0.1"
        ndk {
            abiFilters += listOf("armeabi-v7a", "arm64-v8a")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
    // keep the big model files uncompressed so the first-run copy is fast
    androidResources {
        noCompress += listOf("hie", "hpk", "ms", "cfg", "txt", "json")
    }
}

dependencies {
    implementation("net.java.dev.jna:jna:5.14.0@aar")
}
