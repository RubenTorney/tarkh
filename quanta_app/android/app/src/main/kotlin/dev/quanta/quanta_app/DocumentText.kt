package dev.quanta.quanta_app

import android.content.Context
import android.graphics.pdf.PdfRenderer
import android.os.Build
import android.os.ParcelFileDescriptor
import android.util.Xml
import org.xmlpull.v1.XmlPullParser
import java.io.File
import java.util.zip.ZipFile

internal object DocumentText {
    private const val maxBytes = 8 * 1024 * 1024
    private const val maxCharacters = 120_000

    fun extract(context: Context, bytes: ByteArray, extension: String, strings: NativeStrings): String {
        require(bytes.size <= maxBytes) { strings.text("The document exceeds 8 MiB.", "Le document dépasse 8 Mio.") }
        val temporary = File.createTempFile("quanta-document-", ".$extension", context.cacheDir)
        try {
            temporary.writeBytes(bytes)
            val text = when (extension) {
                "pdf" -> pdfText(temporary, strings)
                "docx" -> wordText(temporary, strings)
                "pptx" -> pptxText(temporary, strings)
                else -> error(strings.text("Unknown document format.", "Format de document inconnu."))
            }.trim()
            check(text.isNotEmpty()) { strings.text("No readable text was found in this document.", "Aucun texte lisible dans ce document.") }
            return text
        } finally {
            temporary.delete()
        }
    }

    private fun pdfText(file: File, strings: NativeStrings): String {
        check(Build.VERSION.SDK_INT >= 35) { strings.text("PDF text extraction requires Android 15 or later.", "L’extraction PDF nécessite Android 15 ou ultérieur.") }
        return ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY).use { descriptor ->
            PdfRenderer(descriptor).use { pdf ->
                buildString {
                    for (index in 0 until pdf.pageCount) {
                        pdf.openPage(index).use { page ->
                            val content = page.textContents
                            if (content.isNotEmpty()) {
                                appendLine("Page ${index + 1}")
                                content.forEach {
                                    appendLine(it.text)
                                    checkLength(length, strings)
                                }
                                appendLine()
                            }
                        }
                    }
                }
            }
        }
    }

    private fun wordText(file: File, strings: NativeStrings): String {
        return ZipFile(file).use { document ->
            val body = document.getEntry("word/document.xml")
                ?: error(strings.text("The file does not contain a valid Word document.", "Le fichier ne contient pas de document Word valide."))
            check(body.size in 1..maxBytes.toLong()) { strings.text("The Word document content is too large.", "Le contenu Word est trop volumineux.") }
            document.getInputStream(body).use { stream ->
                val xml = Xml.newPullParser()
                xml.setFeature(XmlPullParser.FEATURE_PROCESS_NAMESPACES, true)
                xml.setFeature(XmlPullParser.FEATURE_PROCESS_DOCDECL, false)
                xml.setInput(stream, null)
                buildString {
                    while (xml.next() != XmlPullParser.END_DOCUMENT) {
                        if (xml.namespace != "http://schemas.openxmlformats.org/wordprocessingml/2006/main" &&
                            xml.namespace != "http://purl.oclc.org/ooxml/wordprocessingml/main"
                        ) continue
                        when {
                            xml.eventType == XmlPullParser.START_TAG && xml.name == "t" ->
                                append(xml.nextText())
                            xml.eventType == XmlPullParser.START_TAG && xml.name == "tab" ->
                                append('\t')
                            xml.eventType == XmlPullParser.START_TAG && xml.name == "br" ||
                                xml.eventType == XmlPullParser.END_TAG && xml.name == "p" ->
                                appendLine()
                        }
                        checkLength(length, strings)
                    }
                }
            }
        }
    }

    private fun pptxText(file: File, strings: NativeStrings): String {
        return ZipFile(file).use { deck ->
            val slideEntries = deck.entries().toList()
                .filter { it.name.matches(Regex("^ppt/slides/slide\\d+\\.xml$")) }
                .sortedBy {
                    Regex("slide(\\d+)\\.xml$").find(it.name)?.groupValues?.get(1)?.toIntOrNull() ?: 0
                }
            check(slideEntries.isNotEmpty()) {
                strings.text("The file does not contain PowerPoint slides.", "Le fichier ne contient aucune diapositive PowerPoint.")
            }
            buildString {
                slideEntries.forEachIndexed { idx, entry ->
                    appendLine("Slide ${idx + 1}")
                    deck.getInputStream(entry).use { stream ->
                        val xml = Xml.newPullParser()
                        xml.setFeature(XmlPullParser.FEATURE_PROCESS_NAMESPACES, true)
                        xml.setFeature(XmlPullParser.FEATURE_PROCESS_DOCDECL, false)
                        xml.setInput(stream, null)
                        while (xml.next() != XmlPullParser.END_DOCUMENT) {
                            if (xml.eventType == XmlPullParser.START_TAG && xml.name == "t") {
                                append(xml.nextText())
                                append(' ')
                            } else if (xml.eventType == XmlPullParser.END_TAG && xml.name == "p") {
                                appendLine()
                            }
                            checkLength(length, strings)
                        }
                    }
                    appendLine()
                }
            }
        }
    }

    private fun checkLength(length: Int, strings: NativeStrings) {
        check(length <= maxCharacters) { strings.text("The text is too long. Attach an excerpt or a shorter document.", "Le texte est trop long. Joignez un extrait ou un document plus court.") }
    }
}
