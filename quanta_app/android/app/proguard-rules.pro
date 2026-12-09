# Keep Tarkh Android native engine, foreground service, and platform channels
# (Flutter, ML Kit, and CameraX already ship their own consumer ProGuard rules in AARs.)
-keep class dev.quanta.quanta_app.** { *; }
-dontwarn com.google.android.play.core.**
-dontwarn com.google.mlkit.**
-dontwarn org.slf4j.**
-dontwarn javax.annotation.**
