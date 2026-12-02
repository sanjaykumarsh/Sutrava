"""Turn uploaded files into text the chunkers understand.

Output is Markdown-flavoured plain text: headings as "#", tables as "| a | b |" rows,
and pages/slides separated by form feeds ("\\f") so the Page strategy can use them.
Each parser also returns structural elements (stored in rag.document_elements).

Supported: PDF (text layer, OCR for scanned pages), DOCX, XLSX, XLS, PPTX, images (OCR),
and text formats (TXT, MD, CSV, JSON, HTML, code ...). Legacy .doc/.ppt are rejected with a
clear message; convert them to .docx/.pptx first.
"""
from __future__ import annotations

import html as html_lib
import io
import logging
import os
import re
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

OCR_LANGS = os.environ.get("OCR_LANGS", "eng+hin")
OCR_MAX_PAGES = int(os.environ.get("OCR_MAX_PAGES", "50"))       # cap on scanned pages per PDF
PDF_MAX_PAGES = int(os.environ.get("PDF_MAX_PAGES", "2000"))
SHEET_MAX_ROWS = int(os.environ.get("SHEET_MAX_ROWS", "5000"))
MIN_PAGE_TEXT = 25           # characters; below this a PDF page is treated as scanned
# change 0045: PDFs are read by the Docling service first (layout: headings, tables with captions, reading order)
DOCLING_URL = os.environ.get("DOCLING_URL", "").rstrip("/")
DOCLING_TIMEOUT = float(os.environ.get("DOCLING_TIMEOUT", "600"))
DOCLING_MAX_PAGES = int(os.environ.get("DOCLING_MAX_PAGES", "300"))      # longer PDFs are read with pypdfium2

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp"}
TEXT_EXTENSIONS = {".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".yaml", ".yml", ".xml", ".log",
                   ".rst", ".py", ".js", ".mjs", ".ts", ".tsx", ".jsx", ".java", ".go", ".rs", ".cs", ".cpp",
                   ".cc", ".c", ".h", ".hpp", ".rb", ".php", ".kt", ".swift", ".scala", ".sql", ".sh", ".ps1"}
HTML_EXTENSIONS = {".html", ".htm"}


class UnsupportedFormat(Exception):
    """The file type can't be parsed; retrying won't help."""


@dataclass
class ParsedDocument:
    text: str
    parser: str
    elements: list[dict] = field(default_factory=list)   # {kind, page, content, section_path}
    page_count: int | None = None
    warnings: list[str] = field(default_factory=list)
    ocr_pages: int = 0

    @property
    def stats(self) -> dict:
        return {"characters": len(self.text), "elements": len(self.elements), "pages": self.page_count,
                "ocr_pages": self.ocr_pages, "warnings": self.warnings}


def extension(filename: str) -> str:
    return "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


def parse(data: bytes, filename: str, mime: str | None = None) -> ParsedDocument:
    ext = extension(filename)
    if ext == ".pdf" or mime == "application/pdf":
        return _pdf(data)
    if ext == ".docx":
        return _docx(data)
    if ext == ".xlsx":
        return _xlsx(data)
    if ext == ".xls":
        return _xls(data)
    if ext == ".pptx":
        return _pptx(data)
    if ext in IMAGE_EXTENSIONS or (mime or "").startswith("image/"):
        return _image(data)
    if ext in HTML_EXTENSIONS or mime == "text/html":
        return _html(data)
    if ext in (".doc", ".ppt", ".rtf", ".odt", ".odp", ".ods"):
        raise UnsupportedFormat(f"{ext} files aren't supported yet. Save the file as .docx/.pptx/.xlsx or PDF "
                                "and upload it again.")
    if ext in TEXT_EXTENSIONS or (mime or "").startswith("text/") or not ext:
        return _text(data)
    raise UnsupportedFormat(f"No parser for {ext or 'this'} files.")


# --------------------------------------------------------------------------- helpers

def _decode(data: bytes) -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).replace("|", "/").replace("\n", " ").strip()


def markdown_table(rows: list[list]) -> str:
    rows = [[_cell(c) for c in r] for r in rows]
    rows = [r for r in rows if any(r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    # drop columns that are empty in every row
    keep = [i for i in range(width) if any(i < len(r) and r[i] for r in rows)]
    rows = [[r[i] if i < len(r) else "" for i in keep] for r in rows]
    if not keep:
        return ""
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "|".join("---" for _ in keep) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def _ocr_image(image) -> str:
    import pytesseract
    image = image.convert("L")
    if max(image.size) < 1500:  # small images OCR better when enlarged
        scale = 1500 / max(image.size)
        image = image.resize((int(image.width * scale), int(image.height * scale)))
    try:
        return pytesseract.image_to_string(image, lang=OCR_LANGS)
    except pytesseract.TesseractError:
        return pytesseract.image_to_string(image, lang="eng")


# --------------------------------------------------------------------------- formats

def _text(data: bytes) -> ParsedDocument:
    text = _decode(data)
    return ParsedDocument(text=text, parser="text", elements=[{"kind": "paragraph", "page": None,
                                                                 "content": text[:20000], "section_path": []}])


def _html(data: bytes) -> ParsedDocument:
    raw = _decode(data)
    raw = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", raw)
    for level in range(1, 7):
        raw = re.sub(rf"(?is)<h{level}[^>]*>(.*?)</h{level}>", lambda m, l=level: f"\n\n{'#' * l} {m.group(1)}\n\n", raw)
    raw = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</li>|</tr>", "\n", raw)
    text = html_lib.unescape(re.sub(r"<[^>]+>", " ", raw))
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text).strip()
    return ParsedDocument(text=text, parser="html")


def _pdf(data: bytes) -> ParsedDocument:
    """Docling first (change 0045), the plain text layer (pypdfium2) if Docling is off, down or fails."""
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as exc:
        raise UnsupportedFormat(f"The PDF can't be opened ({exc}). It may be damaged or password-protected.")
    total = len(pdf)
    text_pages = 0
    if DOCLING_URL and total <= DOCLING_MAX_PAGES:
        for i in range(total):
            textpage = pdf[i].get_textpage()
            text_pages += len(textpage.get_text_bounded().strip()) >= MIN_PAGE_TEXT
            textpage.close()
    pdf.close()
    # a mostly scanned PDF has no layout for Docling to read (its OCR is off; Tesseract reads the scans in both
    # paths), and its page images are what makes Docling slow and memory-hungry
    if DOCLING_URL and total <= DOCLING_MAX_PAGES and text_pages * 2 >= total:
        try:
            return _pdf_docling(data, total)
        except DoclingError as exc:
            log.warning("Docling couldn't read a PDF, using pypdfium2: %s", exc)
            parsed = _pdf_text_layer(data)
            parsed.warnings.append(f"Read without layout (Docling: {exc}).")
            return parsed
    parsed = _pdf_text_layer(data)
    if DOCLING_URL and total > DOCLING_MAX_PAGES:
        parsed.warnings.append(f"Read without layout: {total} pages is over DOCLING_MAX_PAGES ({DOCLING_MAX_PAGES}).")
    return parsed


class DoclingError(Exception):
    pass


# Docling labels: what each becomes. Page headers and footers (running titles, page numbers) are left out.
_DOCLING_SKIP = {"page_header", "page_footer"}
_DOCLING_PARAGRAPH = {"text", "paragraph", "footnote", "reference", "code", "formula", "caption",
                      "checkbox_selected", "checkbox_unselected", "document_index"}


def _pdf_docling(data: bytes, total: int) -> ParsedDocument:
    import httpx
    try:
        resp = httpx.post(f"{DOCLING_URL}/v1/convert/file", timeout=DOCLING_TIMEOUT,
                          files={"files": ("document.pdf", data, "application/pdf")},
                          data={"to_formats": "json", "do_ocr": "false", "image_export_mode": "placeholder",
                                "table_mode": "accurate", "abort_on_error": "true"})
    except httpx.HTTPError as exc:
        raise DoclingError(f"service unreachable ({type(exc).__name__})")
    if resp.status_code != 200:
        raise DoclingError(f"HTTP {resp.status_code}")
    body = resp.json()
    doc = (body.get("document") or {}).get("json_content")
    if body.get("status") not in ("success", "partial_success") or not doc:
        raise DoclingError(f"status {body.get('status')}: {str(body.get('errors') or '')[:120]}")
    return docling_to_parsed(doc, total, data)


def docling_to_parsed(doc: dict, total: int, pdf_bytes: bytes | None = None) -> ParsedDocument:
    """A DoclingDocument (JSON) as the platform's Markdown text, pages separated by form feeds, plus elements.
    Headings become "#" lines and set the section path; a table becomes a Markdown table with its caption on the
    line before it (so the chunker keeps them together); pages Docling found no text on are OCR'd as before."""
    def resolve(ref: str):
        _, kind, idx = ref.split("/", 2)
        return kind, doc.get(kind, [])[int(idx)]

    pages: dict[int, list[str]] = {}
    elements: list[dict] = []
    path: list[tuple[int, str]] = []
    seen: set[str] = set()

    def page_of(item) -> int:
        prov = item.get("prov") or []
        return int(prov[0].get("page_no") or 1) if prov else 1

    def emit(page: int, kind: str, text: str) -> None:
        pages.setdefault(page, []).append(text)
        elements.append({"kind": kind, "page": page, "content": text, "section_path": [t for _, t in path]})

    def walk(ref: str, in_list: bool = False) -> None:
        nonlocal path
        if ref in seen:
            return
        seen.add(ref)
        kind, item = resolve(ref)
        label = item.get("label") or ""
        if kind == "texts":
            text = (item.get("text") or "").strip()
            if not text or label in _DOCLING_SKIP:
                return
            page = page_of(item)
            if label in ("title", "section_header"):
                level = 1 if label == "title" else min(6, int(item.get("level") or 1) + 1)
                path = [p for p in path if p[0] < level] + [(level, text)]
                emit(page, "heading", f"{'#' * level} {text}")
                elements[-1]["content"] = text
            elif label == "list_item" or in_list:
                marker = (item.get("marker") or "-").strip() or "-"
                emit(page, "list", f"{marker} {text}" if not text.startswith(marker) else text)
            else:
                emit(page, "paragraph", text)
        elif kind == "tables":
            for cap in item.get("captions") or []:          # caption first, on its own line, right before the table
                walk(cap["$ref"])
            grid = ((item.get("data") or {}).get("grid")) or []
            md = markdown_table([[(cell or {}).get("text", "") for cell in row] for row in grid])
            if md:
                emit(page_of(item), "table", md)
        elif kind == "pictures":
            for cap in item.get("captions") or []:
                walk(cap["$ref"])
        for child in item.get("children") or []:
            walk(child["$ref"], in_list=in_list or (kind == "groups" and label in ("list", "ordered_list")))

    for child in (doc.get("body") or {}).get("children") or []:
        walk(child["$ref"])

    total = max([total, *pages.keys()]) if pages else total
    texts = ["\n\n".join(pages.get(n, [])) for n in range(1, total + 1)]
    ocr_pages, warnings = 0, []
    scanned = [n for n in range(1, total + 1) if len(texts[n - 1]) < MIN_PAGE_TEXT]
    if scanned and pdf_bytes is not None:
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(pdf_bytes)
        for n in scanned:
            if ocr_pages >= OCR_MAX_PAGES:
                warnings.append(f"OCR stopped after {OCR_MAX_PAGES} scanned pages (OCR_MAX_PAGES).")
                break
            page = pdf[n - 1]
            text = _ocr_image(page.render(scale=2).to_pil()).strip()
            page.close()
            ocr_pages += 1
            if text:
                texts[n - 1] = text
                elements.append({"kind": "image", "page": n, "content": text, "section_path": []})
        pdf.close()
        elements.sort(key=lambda e: e["page"] or 0)
    return ParsedDocument(text="\f".join(texts), parser="docling" + ("+tesseract" if ocr_pages else ""),
                          elements=elements, page_count=total, warnings=warnings, ocr_pages=ocr_pages)


def _pdf_text_layer(data: bytes) -> ParsedDocument:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(data)
    pages, elements, warnings = [], [], []
    ocr_pages = 0
    total = len(pdf)
    if total > PDF_MAX_PAGES:
        warnings.append(f"Only the first {PDF_MAX_PAGES} of {total} pages were read.")
    for i in range(min(total, PDF_MAX_PAGES)):
        page = pdf[i]
        textpage = page.get_textpage()
        text = textpage.get_text_bounded().replace("\r\n", "\n").strip()
        textpage.close()
        if len(text) < MIN_PAGE_TEXT:
            if ocr_pages < OCR_MAX_PAGES:
                image = page.render(scale=2).to_pil()
                text = _ocr_image(image).strip()
                ocr_pages += 1
                kind = "image"
            else:
                kind = "other"
                if ocr_pages == OCR_MAX_PAGES:
                    warnings.append(f"OCR stopped after {OCR_MAX_PAGES} scanned pages (OCR_MAX_PAGES).")
                    ocr_pages += 1  # warn once
        else:
            kind = "paragraph"
        page.close()
        pages.append(text)
        if text:
            elements.append({"kind": kind, "page": i + 1, "content": text, "section_path": []})
    pdf.close()
    return ParsedDocument(text="\f".join(pages), parser="pypdfium2" + ("+tesseract" if ocr_pages else ""),
                          elements=elements, page_count=total, warnings=warnings,
                          ocr_pages=min(ocr_pages, OCR_MAX_PAGES))


def _docx(data: bytes) -> ParsedDocument:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(io.BytesIO(data))
    parts, elements = [], []
    path: list[tuple[int, str]] = []
    for block in document.element.body.iterchildren():
        tag = block.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(block, document)
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name if para.style is not None else "") or ""
            m = re.match(r"Heading (\d)", style)
            if style == "Title" or m:
                level = 1 if style == "Title" else int(m.group(1))
                path = [p for p in path if p[0] < level] + [(level, text)]
                parts.append(f"{'#' * level} {text}")
                elements.append({"kind": "heading", "page": None, "content": text,
                                 "section_path": [t for _, t in path]})
            else:
                bullet = "- " if "List" in style else ""
                parts.append(bullet + text)
                elements.append({"kind": "list" if bullet else "paragraph", "page": None, "content": text,
                                 "section_path": [t for _, t in path]})
        elif tag == "tbl":
            table = Table(block, document)
            rows = [[cell.text for cell in row.cells] for row in table.rows]
            md = markdown_table(rows)
            if md:
                parts.append(md)
                elements.append({"kind": "table", "page": None, "content": md,
                                 "section_path": [t for _, t in path]})
    return ParsedDocument(text="\n\n".join(parts), parser="python-docx", elements=elements)


SHEET_EXTENSIONS = {".xlsx", ".xls", ".csv", ".tsv"}


def read_sheets(data: bytes, filename: str) -> list[tuple[str, list[list]]]:
    """(sheet name, rows) for a spreadsheet or CSV; used for chunking and for loading query tables.
    Cells keep their types (numbers, dates) where the format has them."""
    ext = os.path.splitext(filename.lower())[1]
    if ext == ".xlsx":
        return _xlsx_sheets(data)
    if ext == ".xls":
        return _xls_sheets(data)
    if ext in (".csv", ".tsv"):
        import csv
        text = data.decode("utf-8-sig", "replace")
        rows = list(csv.reader(io.StringIO(text), delimiter="\t" if ext == ".tsv" else ","))[:SHEET_MAX_ROWS]
        return [(os.path.splitext(os.path.basename(filename))[0], rows)]
    return []


def _xlsx_sheets(data: bytes) -> list[tuple[str, list[list]]]:
    import openpyxl

    wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    sheets = []
    for ws in wb.worksheets:
        rows = []
        for i, row in enumerate(ws.iter_rows(values_only=True)):
            if i >= SHEET_MAX_ROWS:
                break
            rows.append(list(row))
        sheets.append((ws.title, rows))
    wb.close()
    return sheets


def _xls_sheets(data: bytes) -> list[tuple[str, list[list]]]:
    import xlrd

    try:
        book = xlrd.open_workbook(file_contents=data)
    except xlrd.XLRDError as exc:
        raise UnsupportedFormat(f"The .xls file can't be read ({exc}).")
    sheets = []
    for sheet in book.sheets():
        rows = []
        for r in range(min(sheet.nrows, SHEET_MAX_ROWS)):
            row = []
            for c in range(sheet.ncols):
                cell = sheet.cell(r, c)
                if cell.ctype == xlrd.XL_CELL_DATE:      # dates are stored as numbers in .xls
                    try:
                        row.append(xlrd.xldate.xldate_as_datetime(cell.value, book.datemode))
                        continue
                    except (ValueError, OverflowError):
                        pass
                row.append(cell.value)
            rows.append(row)
        sheets.append((sheet.name, rows))
    return sheets


def _xlsx(data: bytes) -> ParsedDocument:
    return _sheets_to_doc(_xlsx_sheets(data), "openpyxl")


def _xls(data: bytes) -> ParsedDocument:
    return _sheets_to_doc(_xls_sheets(data), "xlrd")


def _sheets_to_doc(sheets: list[tuple[str, list[list]]], parser: str) -> ParsedDocument:
    parts, elements, warnings = [], [], []
    for title, rows in sheets:
        md = markdown_table(rows)
        if not md:
            continue
        if len(rows) >= SHEET_MAX_ROWS:
            warnings.append(f"Sheet '{title}': only the first {SHEET_MAX_ROWS} rows were read.")
        parts.append(f"## Sheet: {title}\n\n{md}")
        elements.append({"kind": "table", "page": None, "content": md, "section_path": [title]})
    return ParsedDocument(text="\n\n".join(parts), parser=parser, elements=elements,
                          page_count=len(sheets), warnings=warnings)


def _pptx(data: bytes) -> ParsedDocument:
    from pptx import Presentation

    prs = Presentation(io.BytesIO(data))
    slides, elements = [], []
    for number, slide in enumerate(prs.slides, start=1):
        title = slide.shapes.title.text.strip() if slide.shapes.title is not None and slide.shapes.title.has_text_frame else ""
        lines = [f"# Slide {number}" + (f": {title}" if title else "")]
        for shape in slide.shapes:
            if shape == slide.shapes.title:
                continue
            if shape.has_text_frame and shape.text_frame.text.strip():
                lines.append(shape.text_frame.text.strip())
            elif getattr(shape, "has_table", False) and shape.has_table:
                lines.append(markdown_table([[c.text for c in r.cells] for r in shape.table.rows]))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip():
            lines.append("Notes: " + slide.notes_slide.notes_text_frame.text.strip())
        text = "\n\n".join(l for l in lines if l)
        slides.append(text)
        elements.append({"kind": "paragraph", "page": number, "content": text,
                         "section_path": [title or f"Slide {number}"]})
    return ParsedDocument(text="\f".join(slides), parser="python-pptx", elements=elements, page_count=len(slides))


def _image(data: bytes) -> ParsedDocument:
    from PIL import Image, UnidentifiedImageError

    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise UnsupportedFormat(f"The image can't be opened ({exc}).")
    text = _ocr_image(image).strip()
    warnings = [] if text else ["OCR found no text in the image."]
    return ParsedDocument(text=text, parser="tesseract", ocr_pages=1, page_count=1, warnings=warnings,
                          elements=[{"kind": "image", "page": 1, "content": text, "section_path": []}] if text else [])
