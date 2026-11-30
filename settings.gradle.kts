pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        // LiteRT (com.google.ai.edge.litert) is served from Google Maven.
        google()
        // OpenCV (org.opencv:opencv) and coroutines are on Maven Central.
        mavenCentral()
    }
}
rootProject.name = "adas-s24"
include(":app")
