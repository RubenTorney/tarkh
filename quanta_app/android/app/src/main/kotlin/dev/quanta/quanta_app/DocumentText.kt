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
                "xlsx" -> xlsxText(temporary, strings)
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
                    appendLine("## Slide ${idx + 1}")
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

    private fun xlsxColIndex(cellRef: String?): Int {
        if (cellRef.isNullOrBlank()) return -1
        var col = 0
        var seen = false
        for (ch in cellRef) {
            if (ch in 'A'..'Z') {
                col = col * 26 + (ch - 'A' + 1)
                seen = true
            } else if (ch in 'a'..'z') {
                col = col * 26 + (ch - 'a' + 1)
                seen = true
            } else {
                break
            }
        }
        return if (seen) col - 1 else -1
    }

    private fun xlsxText(file: File, strings: NativeStrings): String {
        return ZipFile(file).use { book ->
            // 1. Parse optional shared string table
            val sharedStrings = mutableListOf<String>()
            book.getEntry("xl/sharedStrings.xml")?.let { sst ->
                if (sst.size in 1..maxBytes.toLong()) {
                    book.getInputStream(sst).use { stream ->
                        val xml = Xml.newPullParser()
                        xml.setFeature(XmlPullParser.FEATURE_PROCESS_NAMESPACES, true)
                        xml.setFeature(XmlPullParser.FEATURE_PROCESS_DOCDECL, false)
                        xml.setInput(stream, null)
                        var inSi = false
                        val cur = StringBuilder()
                        while (xml.next() != XmlPullParser.END_DOCUMENT) {
                            when {
                                xml.eventType == XmlPullParser.START_TAG && xml.name == "si" -> {
                                    inSi = true
                                    cur.clear()
                                }
                                xml.eventType == XmlPullParser.START_TAG && xml.name == "t" && inSi -> {
                                    cur.append(xml.nextText())
                                }
                                xml.eventType == XmlPullParser.END_TAG && xml.name == "si" -> {
                                    sharedStrings.add(cur.toString())
                                    inSi = false
                                }
                            }
                        }
                    }
                }
            }

            // 2. Parse optional sheet names from xl/workbook.xml
            val sheetNames = mutableListOf<String>()
            book.getEntry("xl/workbook.xml")?.let { wb ->
                if (wb.size in 1..maxBytes.toLong()) {
                    book.getInputStream(wb).use { stream ->
                        val xml = Xml.newPullParser()
                        xml.setFeature(XmlPullParser.FEATURE_PROCESS_NAMESPACES, true)
                        xml.setFeature(XmlPullParser.FEATURE_PROCESS_DOCDECL, false)
                        xml.setInput(stream, null)
                        while (xml.next() != XmlPullParser.END_DOCUMENT) {
                            if (xml.eventType == XmlPullParser.START_TAG && xml.name == "sheet") {
                                val nm = xml.getAttributeValue(null, "name")?.trim()
                                if (!nm.isNullOrEmpty()) sheetNames.add(nm)
                            }
                        }
                    }
                }
            }

            val sheetEntries = book.entries().toList()
                .filter { it.name.matches(Regex("^xl/worksheets/sheet\\d+\\.xml$")) }
                .sortedBy {
                    Regex("sheet(\\d+)\\.xml$").find(it.name)?.groupValues?.get(1)?.toIntOrNull() ?: 0
                }
            check(sheetEntries.isNotEmpty()) {
                strings.text("The file does not contain Excel worksheets.", "Le fichier ne contient aucune feuille Excel.")
            }

            buildString {
                sheetEntries.forEachIndexed { idx, entry ->
                    val sName = sheetNames.getOrNull(idx) ?: "Sheet ${idx + 1}"
                    val rows = mutableListOf<List<String>>()
                    var maxCols = 0
                    book.getInputStream(entry).use { stream ->
                        val xml = Xml.newPullParser()
                        xml.setFeature(XmlPullParser.FEATURE_PROCESS_NAMESPACES, true)
                        xml.setFeature(XmlPullParser.FEATURE_PROCESS_DOCDECL, false)
                        xml.setInput(stream, null)
                        var curRow: MutableList<String>? = null
                        var cellType = ""
                        var cellCol = -1
                        val cellVal = StringBuilder()
                        var inCell = false
                        while (xml.next() != XmlPullParser.END_DOCUMENT) {
                            when {
                                xml.eventType == XmlPullParser.START_TAG && xml.name == "row" -> {
                                    curRow = mutableListOf()
                                }
                                xml.eventType == XmlPullParser.START_TAG && xml.name == "c" && curRow != null -> {
                                    inCell = true
                                    cellType = xml.getAttributeValue(null, "t").orEmpty()
                                    cellCol = xlsxColIndex(xml.getAttributeValue(null, "r"))
                                    cellVal.clear()
                                }
                                xml.eventType == XmlPullParser.START_TAG && (xml.name == "v" || xml.name == "t") && inCell -> {
                                    cellVal.append(xml.nextText())
                                }
                                xml.eventType == XmlPullParser.END_TAG && xml.name == "c" && curRow != null -> {
                                    val raw = cellVal.toString().trim()
                                    val resolved = if (cellType == "s") {
                                        raw.toIntOrNull()?.let { sharedStrings.getOrNull(it) }.orEmpty()
                                    } else {
                                        raw
                                    }.replace("|", "\\|").replace("\n", " ")
                                    val targetCol = if (cellCol >= 0) cellCol else curRow.size
                                    while (curRow.size <= targetCol) curRow.add("")
                                    curRow[targetCol] = resolved
                                    inCell = false
                                }
                                xml.eventType == XmlPullParser.END_TAG && xml.name == "row" && curRow != null -> {
                                    if (curRow.any { it.isNotBlank() }) {
                                        if (curRow.size > maxCols) maxCols = curRow.size
                                        rows.add(curRow)
                                    }
                                    curRow = null
                                }
                            }
                        }
                    }
                    if (rows.isNotEmpty() && maxCols > 0) {
                        val cols = maxCols.coerceAtMost(32)
                        appendLine("## $sName")
                        val header = rows.first()
                        append("| ")
                        for (c in 0 until cols) {
                            append(header.getOrNull(c)?.ifBlank { "Col ${c + 1}" } ?: "Col ${c + 1}")
                            append(" | ")
                        }
                        appendLine()
                        append("| ")
                        for (c in 0 until cols) append("--- | ")
                        appendLine()
                        for (rIdx in 1 until rows.size) {
                            val r = rows[rIdx]
                            append("| ")
                            for (c in 0 until cols) {
                                append(r.getOrNull(c).orEmpty())
                                append(" | ")
                            }
                            appendLine()
                            checkLength(length, strings)
                        }
                        appendLine()
                    }
                }
            }
        }
    }

    private fun checkLength(length: Int, strings: NativeStrings) {
        check(length <= maxCharacters) { strings.text("The text is too long. Attach an excerpt or a shorter document.", "Le texte est trop long. Joignez un extrait ou un document plus court.") }
    }
}
