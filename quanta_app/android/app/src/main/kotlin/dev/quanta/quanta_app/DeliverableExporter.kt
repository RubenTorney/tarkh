package dev.quanta.quanta_app

import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.graphics.pdf.PdfDocument
import android.text.Layout
import android.text.StaticLayout
import android.text.TextPaint
import androidx.core.content.FileProvider
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

internal object DeliverableExporter {
    fun exportAndShare(
        context: Context,
        format: String,
        title: String,
        content: String,
        language: String?,
        strings: NativeStrings,
    ): Map<String, Any> {
        val dir = File(context.cacheDir, "exports").apply { mkdirs() }
        // Keep export cache tidy (last 20 files)
        dir.listFiles()?.sortedByDescending { it.lastModified() }?.drop(20)?.forEach { it.delete() }

        val stamp = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date())
        val slug = title.lowercase(Locale.US)
            .replace(Regex("[^a-z0-9]+"), "-")
            .trim('-')
            .take(36)
            .ifEmpty { "quanta-export" }

        val (ext, mime) = when (format) {
            "pdf" -> "pdf" to "application/pdf"
            "docx" -> "docx" to "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            "xlsx" -> "xlsx" to "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            "pptx" -> "pptx" to "application/vnd.openxmlformats-officedocument.presentationml.presentation"
            "csv" -> "csv" to "text/csv"
            "md" -> "md" to "text/markdown"
            "code" -> codeExt(language) to "text/plain"
            else -> "txt" to "text/plain"
        }

        val outFile = File(dir, "$slug-$stamp.$ext")
        when (format) {
            "pdf" -> writePdf(outFile, title, content)
            "docx" -> writeDocx(outFile, title, content)
            "xlsx" -> writeXlsx(outFile, title, content)
            "pptx" -> writePptx(outFile, title, content)
            "csv" -> writeCsv(outFile, title, content)
            else -> outFile.writeText(content, Charsets.UTF_8)
        }

        val uri = FileProvider.getUriForFile(context, "${context.packageName}.exports", outFile)
        val share = Intent(Intent.ACTION_SEND).apply {
            type = mime
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_SUBJECT, title)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        val chooser = Intent.createChooser(
            share,
            strings.text("Export deliverable", "Exporter le livrable"),
        ).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        context.startActivity(chooser)

        return mapOf(
            "name" to outFile.name,
            "path" to outFile.path,
            "bytes" to outFile.length(),
        )
    }

    private fun codeExt(lang: String?): String = when (lang?.trim()?.lowercase(Locale.US)) {
        "python", "py" -> "py"
        "dart" -> "dart"
        "cpp", "c++", "cc", "cxx" -> "cpp"
        "c" -> "c"
        "h", "hpp" -> "hpp"
        "rust", "rs" -> "rs"
        "javascript", "js" -> "js"
        "typescript", "ts" -> "ts"
        "tsx" -> "tsx"
        "jsx" -> "jsx"
        "kotlin", "kt" -> "kt"
        "java" -> "java"
        "go", "golang" -> "go"
        "bash", "sh", "shell", "zsh" -> "sh"
        "sql" -> "sql"
        "html", "htm" -> "html"
        "css" -> "css"
        "json" -> "json"
        "yaml", "yml" -> "yaml"
        "xml" -> "xml"
        "markdown", "md" -> "md"
        else -> "txt"
    }

    private fun writePdf(outFile: File, title: String, markdown: String) {
        val pageW = 595 // A4 points
        val pageH = 842
        val margin = 44
        val contentW = pageW - margin * 2
        val bottomLimit = pageH - 52

        val doc = PdfDocument()
        var pageNum = 1
        var page = doc.startPage(PdfDocument.PageInfo.Builder(pageW, pageH, pageNum).create())
        var canvas = page.canvas
        var y = 48f

        val footerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(120, 128, 140)
            textSize = 9f
        }
        val accentPaint = Paint().apply { color = Color.rgb(24, 90, 219) }
        val codeBgPaint = Paint().apply { color = Color.rgb(241, 245, 249) }
        val codeBorderPaint = Paint().apply {
            color = Color.rgb(203, 213, 225)
            style = Paint.Style.STROKE
            strokeWidth = 1f
        }

        fun finishPage() {
            canvas.drawText("Tarkh · Page $pageNum", margin.toFloat(), (pageH - 22).toFloat(), footerPaint)
            doc.finishPage(page)
        }

        fun nextPage() {
            finishPage()
            pageNum++
            page = doc.startPage(PdfDocument.PageInfo.Builder(pageW, pageH, pageNum).create())
            canvas = page.canvas
            y = 48f
        }

        fun drawWrapped(text: String, paint: TextPaint, indent: Int = 0, extraAfter: Float = 8f, codeBox: Boolean = false) {
            val w = (contentW - indent - if (codeBox) 16 else 0).coerceAtLeast(100)
            val layout = StaticLayout.Builder.obtain(text, 0, text.length, paint, w)
                .setAlignment(Layout.Alignment.ALIGN_NORMAL)
                .setLineSpacing(2f, 1.15f)
                .build()
            val h = layout.height + if (codeBox) 14f else 0f
            if (y + h > bottomLimit && y > 64f) {
                nextPage()
            }
            if (codeBox) {
                val top = y - 4f
                val bottom = y + layout.height + 10f
                canvas.drawRoundRect(
                    (margin + indent).toFloat(),
                    top,
                    (pageW - margin).toFloat(),
                    bottom,
                    6f,
                    6f,
                    codeBgPaint,
                )
                canvas.drawRoundRect(
                    (margin + indent).toFloat(),
                    top,
                    (pageW - margin).toFloat(),
                    bottom,
                    6f,
                    6f,
                    codeBorderPaint,
                )
                canvas.save()
                canvas.translate((margin + indent + 8).toFloat(), y + 3f)
                layout.draw(canvas)
                canvas.restore()
                y = bottom + extraAfter
            } else {
                canvas.save()
                canvas.translate((margin + indent).toFloat(), y)
                layout.draw(canvas)
                canvas.restore()
                y += layout.height + extraAfter
            }
        }

        val titlePaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(15, 23, 42)
            textSize = 19f
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
        }
        val h1Paint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(15, 23, 42)
            textSize = 15f
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
        }
        val h2Paint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(30, 41, 59)
            textSize = 13f
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
        }
        val bodyPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(30, 41, 59)
            textSize = 10.5f
            typeface = Typeface.SANS_SERIF
        }
        val codePaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(15, 23, 42)
            textSize = 8.8f
            typeface = Typeface.MONOSPACE
        }

        // Document title + accent bar
        drawWrapped(title.ifBlank { "Tarkh Document" }, titlePaint, extraAfter = 6f)
        canvas.drawRect(margin.toFloat(), y - 2f, (margin + 72).toFloat(), y + 1f, accentPaint)
        y += 12f

        val lines = markdown.replace("\r\n", "\n").split('\n')
        var i = 0
        while (i < lines.size) {
            val line = lines[i]
            val trimmed = line.trim()
            if (trimmed.isEmpty()) {
                i++
                continue
            }
            if (trimmed.startsWith("```")) {
                val buf = StringBuilder()
                i++
                while (i < lines.size && !lines[i].trim().startsWith("```")) {
                    if (buf.isNotEmpty()) buf.append('\n')
                    buf.append(lines[i])
                    i++
                }
                if (i < lines.size) i++
                val codeLines = buf.toString().split('\n')
                // Chunk long code blocks across pages cleanly
                var c = 0
                while (c < codeLines.size) {
                    val end = minOf(c + 34, codeLines.size)
                    drawWrapped(codeLines.subList(c, end).joinToString("\n"), codePaint, extraAfter = 10f, codeBox = true)
                    c = end
                }
                continue
            }
            val cleanInline = stripInlineMd(trimmed)
            when {
                trimmed.startsWith("# ") -> drawWrapped(stripInlineMd(trimmed.removePrefix("# ")), h1Paint, extraAfter = 8f)
                trimmed.startsWith("## ") -> drawWrapped(stripInlineMd(trimmed.removePrefix("## ")), h2Paint, extraAfter = 6f)
                trimmed.startsWith("### ") -> drawWrapped(stripInlineMd(trimmed.removePrefix("### ")), h2Paint, extraAfter = 5f)
                trimmed.startsWith("- ") || trimmed.startsWith("* ") ->
                    drawWrapped("•  ${stripInlineMd(trimmed.substring(2))}", bodyPaint, indent = 10, extraAfter = 4f)
                else -> drawWrapped(cleanInline, bodyPaint, extraAfter = 6f)
            }
            i++
        }

        finishPage()
        FileOutputStream(outFile).use { doc.writeTo(it) }
        doc.close()
    }

    private data class SlideData(val title: String, val bullets: MutableList<String>)

    private fun writePptx(outFile: File, deckTitle: String, markdown: String) {
        val slides = mutableListOf<SlideData>()
        var current = SlideData(deckTitle.ifBlank { "Tarkh Presentation" }, mutableListOf())
        val lines = markdown.replace("\r\n", "\n").split('\n')
        var inCode = false
        for (raw in lines) {
            val t = raw.trim()
            if (t.startsWith("```")) {
                inCode = !inCode
                continue
            }
            if (t.isEmpty()) continue
            if (!inCode && (t.startsWith("# ") || t.startsWith("## "))) {
                val heading = stripInlineMd(t.replace(Regex("^#+\\s*"), ""))
                if (current.bullets.isNotEmpty() || slides.isNotEmpty()) {
                    if (current.bullets.isNotEmpty() || current.title.isNotBlank()) slides.add(current)
                    current = SlideData(heading, mutableListOf())
                } else {
                    current = SlideData(heading, mutableListOf())
                }
            } else {
                if (!inCode && isMdTableSeparator(t)) continue
                val text = if (!inCode && t.contains('|')) {
                    val cells = parseMdTableRow(t).filter { it.isNotBlank() }
                    if (cells.size >= 2) "${cells.first()} : ${cells.drop(1).joinToString(" · ")}"
                    else cells.joinToString(" ")
                } else {
                    if (inCode) raw else stripInlineMd(t.removePrefix("- ").removePrefix("* "))
                }
                if (text.isNotBlank()) {
                    current.bullets.add(text.take(220))
                    if (current.bullets.size >= 7) {
                        slides.add(current)
                        current = SlideData("${current.title} (cont.)", mutableListOf())
                    }
                }
            }
        }
        if (current.bullets.isNotEmpty() || slides.isEmpty()) {
            slides.add(current)
        }

        ZipOutputStream(FileOutputStream(outFile)).use { zip ->
            fun put(path: String, xml: String) {
                zip.putNextEntry(ZipEntry(path))
                zip.write(xml.toByteArray(Charsets.UTF_8))
                zip.closeEntry()
            }

            val slideOverrides = slides.indices.joinToString("\n") { idx ->
                """  <Override PartName="/ppt/slides/slide${idx + 1}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>"""
            }
            put(
                "[Content_Types].xml",
                """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>
  <Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>
  <Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>
  <Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>
$slideOverrides
</Types>""",
            )

            put(
                "_rels/.rels",
                """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>
</Relationships>""",
            )

            val sldIdLst = slides.indices.joinToString("\n") { idx ->
                """    <p:sldId id="${256 + idx}" r:id="rId${idx + 2}"/>"""
            }
            put(
                "ppt/presentation.xml",
                """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>
  <p:sldIdLst>
$sldIdLst
  </p:sldIdLst>
  <p:sldSz cx="12192000" cy="6858000"/>
  <p:notesSz cx="6858000" cy="9144000"/>
</p:presentation>""",
            )

            val presRels = slides.indices.joinToString("\n") { idx ->
                """  <Relationship Id="rId${idx + 2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide${idx + 1}.xml"/>"""
            }
            put(
                "ppt/_rels/presentation.xml.rels",
                """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>
$presRels
</Relationships>""",
            )

            put(
                "ppt/slideMasters/slideMaster1.xml",
                """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/></p:spTree></p:cSld>
  <p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>
  <p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>
</p:sldMaster>""",
            )

            put(
                "ppt/slideMasters/_rels/slideMaster1.xml.rels",
                """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>
</Relationships>""",
            )

            put(
                "ppt/slideLayouts/slideLayout1.xml",
                """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank">
  <p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/></p:spTree></p:cSld>
</p:sldLayout>""",
            )

            put(
                "ppt/slideLayouts/_rels/slideLayout1.xml.rels",
                """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>
</Relationships>""",
            )

            put(
                "ppt/theme/theme1.xml",
                """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="QuantaTheme">
  <a:themeElements>
    <a:clrScheme name="Quanta">
      <a:dk1><a:srgbClr val="0F172A"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>
      <a:dk2><a:srgbClr val="1E293B"/></a:dk2><a:lt2><a:srgbClr val="F8FAFC"/></a:lt2>
      <a:accent1><a:srgbClr val="2563EB"/></a:accent1><a:accent2><a:srgbClr val="0EA5E9"/></a:accent2>
      <a:accent3><a:srgbClr val="10B981"/></a:accent3><a:accent4><a:srgbClr val="F59E0B"/></a:accent4>
      <a:accent5><a:srgbClr val="8B5CF6"/></a:accent5><a:accent6><a:srgbClr val="EF4444"/></a:accent6>
      <a:hlink><a:srgbClr val="2563EB"/></a:hlink><a:folHlink><a:srgbClr val="6366F1"/></a:folHlink>
    </a:clrScheme>
    <a:fontScheme name="QuantaFont">
      <a:majorFont><a:latin typeface="Calibri"/><a:ea typeface=""/><a:cs typeface=""/></a:majorFont>
      <a:minorFont><a:latin typeface="Calibri"/><a:ea typeface=""/><a:cs typeface=""/></a:minorFont>
    </a:fontScheme>
    <a:fmtScheme name="QuantaFmt">
      <a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst>
      <a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>
      <a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>
      <a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst>
    </a:fmtScheme>
  </a:themeElements>
</a:theme>""",
            )

            slides.forEachIndexed { idx, slide ->
                val num = idx + 1
                val bulletsXml = slide.bullets.joinToString("\n") { b ->
                    """          <a:p><a:pPr marL="285750" indent="-285750"><a:buChar char="•"/></a:pPr><a:r><a:rPr lang="en-US" sz="2000"><a:solidFill><a:srgbClr val="1E293B"/></a:solidFill></a:rPr><a:t>${xmlEsc(b)}</a:t></a:r></a:p>"""
                }.ifBlank {
                    """          <a:p><a:r><a:rPr lang="en-US" sz="2000"><a:solidFill><a:srgbClr val="64748B"/></a:solidFill></a:rPr><a:t>Generated locally by Tarkh</a:t></a:r></a:p>"""
                }
                put(
                    "ppt/slides/slide$num.xml",
                    """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld>
    <p:bg><p:bgPr><a:solidFill><a:srgbClr val="F8FAFC"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr/>
      <p:sp>
        <p:nvSpPr><p:cNvPr id="2" name="TopBar"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
        <p:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="12192000" cy="152400"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:solidFill><a:srgbClr val="2563EB"/></a:solidFill><a:ln><a:noFill/></a:ln></p:spPr>
      </p:sp>
      <p:sp>
        <p:nvSpPr><p:cNvPr id="3" name="Title"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
        <p:spPr><a:xfrm><a:off x="685800" y="457200"/><a:ext cx="10820400" cy="914400"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>
        <p:txBody><a:bodyPr wrap="square"/><a:lstStyle/>
          <a:p><a:r><a:rPr lang="en-US" sz="3200" b="1"><a:solidFill><a:srgbClr val="0F172A"/></a:solidFill></a:rPr><a:t>${xmlEsc(slide.title)}</a:t></a:r></a:p>
        </p:txBody>
      </p:sp>
      <p:sp>
        <p:nvSpPr><p:cNvPr id="4" name="Body"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
        <p:spPr><a:xfrm><a:off x="685800" y="1524000"/><a:ext cx="10820400" cy="4648200"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>
        <p:txBody><a:bodyPr wrap="square"/><a:lstStyle/>
$bulletsXml
        </p:txBody>
      </p:sp>
      <p:sp>
        <p:nvSpPr><p:cNvPr id="5" name="Footer"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
        <p:spPr><a:xfrm><a:off x="685800" y="6324600"/><a:ext cx="10820400" cy="342900"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>
        <p:txBody><a:bodyPr/><a:lstStyle/>
          <a:p><a:r><a:rPr lang="en-US" sz="1100"><a:solidFill><a:srgbClr val="64748B"/></a:solidFill></a:rPr><a:t>Tarkh Local AI · Slide $num / ${slides.size}</a:t></a:r></a:p>
        </p:txBody>
      </p:sp>
    </p:spTree>
  </p:cSld>
</p:sld>""",
                )
                put(
                    "ppt/slides/_rels/slide$num.xml.rels",
                    """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>
</Relationships>""",
                )
            }
        }
    }

    private data class SheetTable(val name: String, val rows: List<List<String>>)

    private fun isMdTableSeparator(line: String): Boolean {
        val t = line.trim().removePrefix("|").removeSuffix("|").trim()
        if (t.isEmpty()) return false
        return t.split('|').all { cell ->
            val c = cell.trim()
            c.isNotEmpty() && c.all { it == '-' || it == ':' }
        }
    }

    private fun parseMdTableRow(line: String): List<String> {
        val t = line.trim().removePrefix("|").removeSuffix("|")
        return t.split('|').map { stripInlineMd(it.trim()) }
    }

    private fun extractTablesForSpreadsheet(title: String, markdown: String): List<SheetTable> {
        val tables = mutableListOf<SheetTable>()
        val lines = markdown.replace("\r\n", "\n").split('\n')
        var currentHeading = title.ifBlank { "Sheet 1" }
        var i = 0
        var inCode = false
        while (i < lines.size) {
            val raw = lines[i]
            val t = raw.trim()
            if (t.startsWith("```")) {
                inCode = !inCode
                i++
                continue
            }
            if (!inCode && t.startsWith("#")) {
                currentHeading = stripInlineMd(t.replace(Regex("^#+\\s*"), "")).ifBlank { currentHeading }
                i++
                continue
            }
            if (!inCode && t.contains('|') && i + 1 < lines.size && isMdTableSeparator(lines[i + 1])) {
                val rows = mutableListOf<List<String>>()
                rows.add(parseMdTableRow(raw))
                i += 2
                while (i < lines.size) {
                    val r = lines[i].trim()
                    if (r.isEmpty() || !r.contains('|')) break
                    rows.add(parseMdTableRow(lines[i]))
                    i++
                }
                if (rows.isNotEmpty()) {
                    tables.add(SheetTable(currentHeading, rows))
                }
                continue
            }
            i++
        }
        if (tables.isNotEmpty()) return tables

        // No Markdown tables found: synthesize a clean structured workbook from headings & items
        val fallbackRows = mutableListOf<List<String>>()
        fallbackRows.add(listOf("Section", "Item", "Details"))
        var sec = title.ifBlank { "Document" }
        inCode = false
        for (raw in lines) {
            val t = raw.trim()
            if (t.startsWith("```")) {
                inCode = !inCode
                continue
            }
            if (t.isEmpty()) continue
            if (!inCode && t.startsWith("#")) {
                sec = stripInlineMd(t.replace(Regex("^#+\\s*"), "")).ifBlank { sec }
                continue
            }
            val clean = stripInlineMd(t.removePrefix("- ").removePrefix("* ").replace(Regex("^\\d+\\.\\s+"), ""))
            val colonIdx = clean.indexOf(':')
            if (colonIdx in 1..48 && colonIdx + 1 < clean.length) {
                fallbackRows.add(listOf(sec, clean.substring(0, colonIdx).trim(), clean.substring(colonIdx + 1).trim()))
            } else {
                fallbackRows.add(listOf(sec, clean, ""))
            }
        }
        if (fallbackRows.size == 1) {
            fallbackRows.add(listOf(title.ifBlank { "Document" }, stripInlineMd(markdown).take(500), ""))
        }
        return listOf(SheetTable(title.ifBlank { "Tarkh Data" }, fallbackRows))
    }

    private fun excelColName(index: Int): String {
        var n = index + 1
        val sb = StringBuilder()
        while (n > 0) {
            val rem = (n - 1) % 26
            sb.append(('A'.code + rem).toChar())
            n = (n - 1) / 26
        }
        return sb.reverse().toString()
    }

    private fun sanitizeSheetName(raw: String, fallbackIdx: Int, used: MutableSet<String>): String {
        val cleaned = raw.replace(Regex("[\\\\/*?:\\[\\]]"), " ").replace(Regex("\\s+"), " ").trim().take(28)
        val base = cleaned.ifEmpty { "Sheet$fallbackIdx" }
        var candidate = base
        var suffix = 2
        while (!used.add(candidate.lowercase(Locale.US))) {
            candidate = "${base.take(25)} $suffix"
            suffix++
        }
        return candidate
    }

    private fun writeXlsx(outFile: File, title: String, markdown: String) {
        val tables = extractTablesForSpreadsheet(title, markdown)
        val usedNames = mutableSetOf<String>()
        val namedTables = tables.mapIndexed { idx, t ->
            sanitizeSheetName(t.name, idx + 1, usedNames) to t.rows
        }

        ZipOutputStream(FileOutputStream(outFile)).use { zip ->
            fun put(path: String, xml: String) {
                zip.putNextEntry(ZipEntry(path))
                zip.write(xml.toByteArray(Charsets.UTF_8))
                zip.closeEntry()
            }

            val sheetOverrides = namedTables.indices.joinToString("\n") { idx ->
                """  <Override PartName="/xl/worksheets/sheet${idx + 1}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>"""
            }
            put(
                "[Content_Types].xml",
                """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>
$sheetOverrides
</Types>""",
            )

            put(
                "_rels/.rels",
                """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>""",
            )

            val sheetsXml = namedTables.mapIndexed { idx, (name, _) ->
                """    <sheet name="${xmlEsc(name)}" sheetId="${idx + 1}" r:id="rId${idx + 1}"/>"""
            }.joinToString("\n")
            put(
                "xl/workbook.xml",
                """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
$sheetsXml
  </sheets>
</workbook>""",
            )

            val wbRels = namedTables.indices.joinToString("\n") { idx ->
                """  <Relationship Id="rId${idx + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet${idx + 1}.xml"/>"""
            }
            put(
                "xl/_rels/workbook.xml.rels",
                """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
$wbRels
  <Relationship Id="rId${namedTables.size + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>""",
            )

            // Style 0 = body cell, Style 1 = bold Swiss-monochrome dark header cell
            put(
                "xl/styles.xml",
                """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <fonts count="2">
    <font><sz val="11"/><color rgb="FF111214"/><name val="Calibri"/></font>
    <font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font>
  </fonts>
  <fills count="3">
    <fill><patternFill patternType="none"/></fill>
    <fill><patternFill patternType="gray125"/></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FF111214"/><bgColor indexed="64"/></patternFill></fill>
  </fills>
  <borders count="2">
    <border><left/><right/><top/><bottom/><diagonal/></border>
    <border>
      <left style="thin"><color rgb="FFD0D5DD"/></left>
      <right style="thin"><color rgb="FFD0D5DD"/></right>
      <top style="thin"><color rgb="FFD0D5DD"/></top>
      <bottom style="thin"><color rgb="FFD0D5DD"/></bottom>
      <diagonal/>
    </border>
  </borders>
  <cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
  <cellXfs count="2">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1"><alignment vertical="top" wrapText="1"/></xf>
    <xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1"><alignment vertical="center" wrapText="1"/></xf>
  </cellXfs>
</styleSheet>""",
            )

            namedTables.forEachIndexed { idx, (_, rows) ->
                val maxCols = rows.maxOfOrNull { it.size }?.coerceAtLeast(1) ?: 1
                val colWidths = IntArray(maxCols) { 14 }
                for (r in rows) {
                    for (c in r.indices) {
                        val w = (r[c].length + 4).coerceIn(12, 48)
                        if (w > colWidths[c]) colWidths[c] = w
                    }
                }
                val colsXml = colWidths.mapIndexed { c, w ->
                    """    <col min="${c + 1}" max="${c + 1}" width="$w" customWidth="1"/>"""
                }.joinToString("\n")

                val rowsXml = buildString {
                    rows.forEachIndexed { rIdx, row ->
                        val rowNum = rIdx + 1
                        val styleId = if (rIdx == 0) 1 else 0
                        append("    <row r=\"$rowNum\">")
                        for (c in 0 until maxCols) {
                            val valStr = row.getOrNull(c).orEmpty()
                            val ref = "${excelColName(c)}$rowNum"
                            val numVal = if (rIdx > 0) valStr.replace(",", ".").toDoubleOrNull() else null
                            if (numVal != null && numVal.isFinite() && !valStr.startsWith("0") || valStr == "0") {
                                append("<c r=\"$ref\" s=\"$styleId\"><v>$numVal</v></c>")
                            } else {
                                append("<c r=\"$ref\" s=\"$styleId\" t=\"inlineStr\"><is><t>${xmlEsc(valStr)}</t></is></c>")
                            }
                        }
                        appendLine("</row>")
                    }
                }
                put(
                    "xl/worksheets/sheet${idx + 1}.xml",
                    """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <cols>
$colsXml
  </cols>
  <sheetData>
$rowsXml  </sheetData>
</worksheet>""",
                )
            }
        }
    }

    private fun writeCsv(outFile: File, title: String, markdown: String) {
        val tables = extractTablesForSpreadsheet(title, markdown)
        val sb = StringBuilder()
        tables.forEachIndexed { tIdx, table ->
            if (tIdx > 0) sb.appendLine()
            for (row in table.rows) {
                sb.appendLine(
                    row.joinToString(",") { cell ->
                        val escaped = cell.replace("\"", "\"\"")
                        if (escaped.contains(',') || escaped.contains('"') || escaped.contains('\n')) "\"$escaped\"" else escaped
                    },
                )
            }
        }
        outFile.writeText(sb.toString(), Charsets.UTF_8)
    }

    private fun writeDocx(outFile: File, title: String, markdown: String) {
        val bodyXml = buildString {
            // Document title header
            appendLine(
                """    <w:p><w:pPr><w:spacing w:after="160"/><w:pBdr><w:bottom w:val="single" w:sz="8" w:space="6" w:color="111214"/></w:pBdr></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="36"/><w:color w:val="111214"/></w:rPr><w:t>${xmlEsc(title.ifBlank { "Tarkh Document" })}</w:t></w:r></w:p>""",
            )
            val lines = markdown.replace("\r\n", "\n").split('\n')
            var i = 0
            var inCode = false
            val codeBuf = StringBuilder()

            fun flushCode() {
                val txt = codeBuf.toString().trimEnd()
                codeBuf.clear()
                if (txt.isEmpty()) return
                for (cl in txt.split('\n')) {
                    appendLine(
                        """    <w:p><w:pPr><w:shd w:val="clear" w:color="auto" w:fill="F3F4F6"/><w:ind w:left="180" w:right="180"/><w:spacing w:before="20" w:after="20"/></w:pPr><w:r><w:rPr><w:rFonts w:ascii="Courier New" w:hAnsi="Courier New"/><w:sz w:val="19"/><w:color w:val="1E293B"/></w:rPr><w:t xml:space="preserve">${xmlEsc(cl)}</w:t></w:r></w:p>""",
                    )
                }
            }

            while (i < lines.size) {
                val raw = lines[i]
                val t = raw.trim()
                if (t.startsWith("```")) {
                    if (inCode) flushCode()
                    inCode = !inCode
                    i++
                    continue
                }
                if (inCode) {
                    codeBuf.appendLine(raw)
                    i++
                    continue
                }
                if (t.isEmpty()) {
                    i++
                    continue
                }
                // Markdown table -> real Word <w:tbl>
                if (t.contains('|') && i + 1 < lines.size && isMdTableSeparator(lines[i + 1])) {
                    val rows = mutableListOf<List<String>>()
                    rows.add(parseMdTableRow(raw))
                    i += 2
                    while (i < lines.size) {
                        val r = lines[i].trim()
                        if (r.isEmpty() || !r.contains('|')) break
                        rows.add(parseMdTableRow(lines[i]))
                        i++
                    }
                    val maxCols = rows.maxOfOrNull { it.size }?.coerceAtLeast(1) ?: 1
                    appendLine("""    <w:tbl><w:tblPr><w:tblW w:w="9360" w:type="dxa"/><w:tblBorders><w:top w:val="single" w:sz="4" w:color="CBD5E1"/><w:bottom w:val="single" w:sz="4" w:color="CBD5E1"/><w:left w:val="single" w:sz="4" w:color="CBD5E1"/><w:right w:val="single" w:sz="4" w:color="CBD5E1"/><w:insideH w:val="single" w:sz="4" w:color="E2E8F0"/><w:insideV w:val="single" w:sz="4" w:color="E2E8F0"/></w:tblBorders></w:tblPr>""")
                    rows.forEachIndexed { rIdx, row ->
                        append("      <w:tr>")
                        for (c in 0 until maxCols) {
                            val cellTxt = row.getOrNull(c).orEmpty()
                            val fill = if (rIdx == 0) "111214" else if (rIdx % 2 == 0) "F8FAFC" else "FFFFFF"
                            val textColor = if (rIdx == 0) "FFFFFF" else "111214"
                            val boldTag = if (rIdx == 0) "<w:b/>" else ""
                            append("""<w:tc><w:tcPr><w:shd w:val="clear" w:color="auto" w:fill="$fill"/></w:tcPr><w:p><w:pPr><w:spacing w:before="60" w:after="60"/></w:pPr><w:r><w:rPr>$boldTag<w:sz w:val="20"/><w:color w:val="$textColor"/></w:rPr><w:t xml:space="preserve">${xmlEsc(cellTxt)}</w:t></w:r></w:p></w:tc>""")
                        }
                        appendLine("</w:tr>")
                    }
                    appendLine("    </w:tbl>")
                    appendLine("""    <w:p><w:pPr><w:spacing w:after="100"/></w:pPr></w:p>""")
                    continue
                }
                when {
                    t.startsWith("### ") -> {
                        val h = stripInlineMd(t.removePrefix("### "))
                        appendLine("""    <w:p><w:pPr><w:spacing w:before="180" w:after="60"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="24"/><w:color w:val="1E293B"/></w:rPr><w:t>${xmlEsc(h)}</w:t></w:r></w:p>""")
                    }
                    t.startsWith("## ") -> {
                        val h = stripInlineMd(t.removePrefix("## "))
                        appendLine("""    <w:p><w:pPr><w:spacing w:before="220" w:after="80"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="28"/><w:color w:val="111214"/></w:rPr><w:t>${xmlEsc(h)}</w:t></w:r></w:p>""")
                    }
                    t.startsWith("# ") -> {
                        val h = stripInlineMd(t.removePrefix("# "))
                        appendLine("""    <w:p><w:pPr><w:spacing w:before="260" w:after="100"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="32"/><w:color w:val="111214"/></w:rPr><w:t>${xmlEsc(h)}</w:t></w:r></w:p>""")
                    }
                    t.startsWith("- ") || t.startsWith("* ") -> {
                        val b = stripInlineMd(t.substring(2).trim())
                        appendLine("""    <w:p><w:pPr><w:ind w:left="360" w:hanging="180"/><w:spacing w:after="60"/></w:pPr><w:r><w:rPr><w:sz w:val="22"/><w:color w:val="111214"/></w:rPr><w:t xml:space="preserve">• ${xmlEsc(b)}</w:t></w:r></w:p>""")
                    }
                    else -> {
                        val p = stripInlineMd(t)
                        appendLine("""    <w:p><w:pPr><w:spacing w:after="100"/></w:pPr><w:r><w:rPr><w:sz w:val="22"/><w:color w:val="111214"/></w:rPr><w:t xml:space="preserve">${xmlEsc(p)}</w:t></w:r></w:p>""")
                    }
                }
                i++
            }
            if (inCode) flushCode()
            appendLine("""    <w:p><w:pPr><w:spacing w:before="240"/></w:pPr><w:r><w:rPr><w:sz w:val="18"/><w:color w:val="64748B"/></w:rPr><w:t>Generated locally with Tarkh</w:t></w:r></w:p>""")
        }

        ZipOutputStream(FileOutputStream(outFile)).use { zip ->
            fun put(path: String, xml: String) {
                zip.putNextEntry(ZipEntry(path))
                zip.write(xml.toByteArray(Charsets.UTF_8))
                zip.closeEntry()
            }
            put(
                "[Content_Types].xml",
                """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>""",
            )
            put(
                "_rels/.rels",
                """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>""",
            )
            put(
                "word/_rels/document.xml.rels",
                """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"/>""",
            )
            put(
                "word/document.xml",
                """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
$bodyXml    <w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134"/></w:sectPr>
  </w:body>
</w:document>""",
            )
        }
    }

    private fun stripInlineMd(s: String): String =
        s.replace(Regex("\\*\\*([^*]+)\\*\\*"), "$1")
            .replace(Regex("\\*([^*]+)\\*"), "$1")
            .replace(Regex("`([^`]+)`"), "$1")

    private fun xmlEsc(s: String): String = buildString(s.length) {
        for (ch in s) {
            when (ch) {
                '&' -> append("&amp;")
                '<' -> append("&lt;")
                '>' -> append("&gt;")
                '"' -> append("&quot;")
                '\'' -> append("&apos;")
                else -> if (ch.code >= 0x20 || ch == '\n' || ch == '\t') append(ch)
            }
        }
    }
}
