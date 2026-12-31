plugins {
    id("com.android.application")
    // The Flutter Gradle Plugin must be applied after the Android and Kotlin Gradle plugins.
    id("dev.flutter.flutter-gradle-plugin")
}

android {
    namespace = "dev.quanta.quanta_app"
    compileSdk = flutter.compileSdkVersion
    ndkVersion = flutter.ndkVersion

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    defaultConfig {
        applicationId = "dev.quanta.quanta_app"
        minSdk = maxOf(flutter.minSdkVersion, 26)
        targetSdk = flutter.targetSdkVersion
        // Uses the version code from pubspec.yaml. When using split APKs, 1000 * ABI_VERSION
        // is added automatically by Flutter. (https://developer.android.com/studio/build/configure-apk-splits#configure-APK-versions)
        // You can force using the value of versionCode by specifying the `-P force-version-code-ignoring-abi=true`
        // flag during build.
        versionCode = flutter.versionCode
        versionName = flutter.versionName
    }

    sourceSets.getByName("main").jniLibs.srcDir(rootProject.file("../.quanta-engine/jniLibs"))
    sourceSets.getByName("main").assets.srcDir(rootProject.file("../.quanta-engine/assets"))
    // Android installs the server in the APK's executable native library directory.
    packaging {
        jniLibs.useLegacyPackaging = true
        resources.excludes += setOf(
            "META-INF/LICENSE*",
            "META-INF/NOTICE*",
            "META-INF/DEPENDENCIES",
            "META-INF/androidx/**/LICENSE.txt",
            "DebugProbesKt.bin",
        )
    }

    testOptions {
        unitTests.isReturnDefaultValues = true
    }

    flavorDimensions += "distribution"
    productFlavors {
        create("github") {
            dimension = "distribution"
        }
        create("play") {
            dimension = "distribution"
        }
    }

    buildTypes {
        release {
            // TODO: Add your own signing config for the release build.
            // Signing with the debug keys for now, so `flutter run --release` works.
            signingConfig = signingConfigs.getByName("debug")
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
    }
}

val buildQuantaEngine by tasks.registering(Exec::class) {
    val script = rootProject.file("../../bin/build-android-engine.sh")
    inputs.files(
        script,
        rootProject.file("../../bin/prepare-inkling-engine.sh"),
        rootProject.file("../../bin/inkling-engine-pins.txt"),
        rootProject.file("../../bin/quanta-engine-cpu.patch"),
        rootProject.file("../../bin/quanta-inkling-cache.patch"),
    )
    inputs.property("llamaSource", providers.environmentVariable("QUANTA_LLAMA_SOURCE").orElse(""))
    outputs.files(
        rootProject.file("../.quanta-engine/jniLibs/arm64-v8a/libquanta_engine.so"),
        rootProject.file("../.quanta-engine/jniLibs/arm64-v8a/libquanta_engine_armv82.so"),
    )
    outputs.dir(rootProject.file("../.quanta-engine/assets"))
    commandLine("bash", script.absolutePath)
}
val buildQuantaCore by tasks.registering(Exec::class) {
    val script = rootProject.file("../../bin/build-quanta-core.sh")
    inputs.files(script)
    inputs.dir(rootProject.file("../../quanta_core"))
    outputs.file(rootProject.file("../.quanta-engine/jniLibs/arm64-v8a/libquanta_core.so"))
    commandLine("bash", script.absolutePath)
}
val bundleQuantaImage by tasks.registering {
    val srcBin = rootProject.file("../../quanta_image/build-android-vulkan/bin/sd-cli-stripped")
    val dstBin = rootProject.file("../.quanta-engine/jniLibs/arm64-v8a/libquanta_image.so")
    val enabled = providers.environmentVariable("TARKH_IMAGE_STUDIO")
        .orElse("false")
        .get()
        .equals("true", ignoreCase = true)
    doLast {
        if (enabled && srcBin.isFile) {
            dstBin.parentFile.mkdirs()
            srcBin.copyTo(dstBin, overwrite = true)
            dstBin.setExecutable(true, false)
        } else if (dstBin.exists()) {
            dstBin.delete()
        }
    }
}
tasks.named("preBuild").configure { dependsOn(buildQuantaEngine, buildQuantaCore, bundleQuantaImage) }

kotlin {
    compilerOptions {
        jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17
    }
}

flutter {
    source = "../.."
}

dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.21.0")
    implementation("org.apache.commons:commons-compress:1.27.1")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")
}
