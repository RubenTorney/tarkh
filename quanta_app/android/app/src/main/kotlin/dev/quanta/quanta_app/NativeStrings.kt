package dev.quanta.quanta_app

internal class NativeStrings {
    @Volatile
    var french = false

    fun text(english: String, frenchText: String) = if (french) frenchText else english
}
