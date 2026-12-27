plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("com.chaquo.python")
}

android {
    namespace = "io.github.jackson33bo.artificialneuron"
    compileSdk = 35

    defaultConfig {
        applicationId = "io.github.jackson33bo.artificialneuron"
        minSdk = 24
        targetSdk = 34
        versionCode = 1
        versionName = "0.1.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        ndk {
            // x86_64 for Bliss OS; arm64-v8a for ARM devices.
            abiFilters += listOf("x86_64", "arm64-v8a")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    lint {
        // The APK is sideloaded, not published on Google Play.
        disable += "ExpiredTargetSdkVersion"
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    }
}

// The engine is not duplicated in git: it is copied from the repository root at build time.
val syncEngine = tasks.register<Sync>("syncEngine") {
    from(rootProject.file("../artificial_neuron")) {
        include("**/*.py")
        into("artificial_neuron")
    }
    into(layout.buildDirectory.dir("engine"))
}

tasks.configureEach {
    if (name.matches(Regex("merge.*PythonSources"))) dependsOn(syncEngine)
}

chaquopy {
    defaultConfig {
        version = "3.11"
        pyc {
            // Ship the engine as readable source so CI can compare it with the repository.
            src = false
        }
    }
    sourceSets {
        getByName("main") {
            srcDir(layout.buildDirectory.dir("engine").get().asFile)
        }
    }
}

dependencies {
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")

    androidTestImplementation("androidx.test:core:1.6.1")
    androidTestImplementation("androidx.test:runner:1.6.2")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
}
