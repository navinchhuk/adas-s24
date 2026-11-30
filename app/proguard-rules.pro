# ProGuard / R8 rules for the ADAS S24 app.
# LiteRT 1.4.2 ships its Java API under org.tensorflow.lite (verified by
# inspecting the 1.4.2 AARs); keep the Interpreter and GPU delegate classes.
-keep class org.tensorflow.lite.** { *; }
-keep class org.tensorflow.lite.gpu.** { *; }
# Keep the LiteRT 2.x package too, so a future upgrade to CompiledModel
# does not get stripped before the migration is finished.
-keep class com.google.ai.edge.litert.** { *; }
-dontwarn com.google.ai.edge.litert.**
# OpenCV native bindings are reached through JNI; keep the Java API.
-keep class org.opencv.** { *; }
-dontwarn org.opencv.**
# CameraX is kept by its own bundled rules; nothing extra is needed here.
# Keep the app's own model/data classes (used reflectively by nothing,
# but cheap insurance against obfuscation surprises in telemetry code).
-keep class com.adas.s24.** { *; }
