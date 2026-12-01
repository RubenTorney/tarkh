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
            "pptx" -> "pptx" to "application/vnd.openxmlformats-officedocument.presentationml.presentation"
            "md" -> "md" to "text/markdown"
            "code" -> codeExt(language) to "text/plain"
            else -> "txt" to "text/plain"
        }

        val outFile = File(dir, "$slug-$stamp.$ext")
        when (format) {
            "pdf" -> writePdf(outFile, title, content)
            "pptx" -> writePptx(outFile, title, content)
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
                val text = if (inCode) raw else stripInlineMd(t.removePrefix("- ").removePrefix("* "))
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
