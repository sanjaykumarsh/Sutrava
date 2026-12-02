"""Parser tests: each test builds a small real file in memory and parses it."""
import io

import pytest

from app import parsers


def test_docx_headings_paragraphs_and_tables():
    import docx
    d = docx.Document()
    d.add_heading("Events Committee", level=1)
    d.add_paragraph("Minutes of the April meeting.")
    d.add_heading("Finances", level=2)
    table = d.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Item", "Amount"
    table.cell(1, 0).text, table.cell(1, 1).text = "Donations", "5000"
    buf = io.BytesIO()
    d.save(buf)
    parsed = parsers.parse(buf.getvalue(), "mom.docx")
    assert "# Events Committee" in parsed.text and "## Finances" in parsed.text
    assert "| Item | Amount |" in parsed.text and "| Donations | 5000 |" in parsed.text
    kinds = [e["kind"] for e in parsed.elements]
    assert kinds == ["heading", "paragraph", "heading", "table"]
    assert parsed.elements[-1]["section_path"] == ["Events Committee", "Finances"]


def test_xlsx_sheets_become_tables():
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Governors"
    ws.append(["Name", "Role"])
    ws.append(["Asha", "Treasurer"])
    ws.append([None, None])
    buf = io.BytesIO()
    wb.save(buf)
    parsed = parsers.parse(buf.getvalue(), "governors.xlsx")
    assert parsed.text.startswith("## Sheet: Governors")
    assert "| Asha | Treasurer |" in parsed.text


def test_pptx_slides_are_pages():
    from pptx import Presentation
    prs = Presentation()
    for title in ("Welcome", "Org structure"):
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = title
        slide.placeholders[1].text = f"Details about {title.lower()}"
    buf = io.BytesIO()
    prs.save(buf)
    parsed = parsers.parse(buf.getvalue(), "deck.pptx")
    pages = parsed.text.split("\f")
    assert len(pages) == 2 and pages[1].startswith("# Slide 2: Org structure")
    assert parsed.page_count == 2


def _pdf_with_text(text: str) -> bytes:
    """A minimal valid one-page PDF with a text layer."""
    stream = f"BT /F1 18 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode())
    return out.getvalue()


def test_pdf_text_layer():
    parsed = parsers.parse(_pdf_with_text("Annual report of the community trust"), "report.pdf")
    assert "Annual report of the community trust" in parsed.text
    assert parsed.page_count == 1 and parsed.ocr_pages == 0 and parsed.parser == "pypdfium2"


def test_image_ocr():
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (1400, 220), "white")
    ImageDraw.Draw(img).text((40, 60), "Donation receipt 2025", fill="black",
                             font=ImageFont.load_default(size=72))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    parsed = parsers.parse(buf.getvalue(), "receipt.png")
    assert "donation" in parsed.text.lower() and "receipt" in parsed.text.lower()
    assert parsed.ocr_pages == 1


def test_html_and_text():
    html = b"<html><head><style>x{}</style></head><body><h1>Title</h1><p>Hello &amp; welcome</p></body></html>"
    parsed = parsers.parse(html, "page.html")
    assert "# Title" in parsed.text and "Hello & welcome" in parsed.text and "x{}" not in parsed.text
    assert parsers.parse("café".encode("utf-8"), "a.txt").text == "café"
    assert parsers.parse("café".encode("cp1252"), "a.txt").text == "café"


@pytest.mark.parametrize("name", ["old.doc", "old.ppt"])
def test_legacy_formats_are_rejected_clearly(name):
    with pytest.raises(parsers.UnsupportedFormat, match="Save the file as"):
        parsers.parse(b"binary", name)


def test_broken_pdf_is_rejected():
    with pytest.raises(parsers.UnsupportedFormat):
        parsers.parse(b"%PDF-1.4 garbage", "broken.pdf")


# ---- change 0045: Docling ------------------------------------------------------------------------------------
def _docling_doc():
    """A small DoclingDocument, shaped like docling-serve's json_content: title, section, a table with its caption
    after it in reading order, a list, a running page header, and an empty second page (a scan)."""
    prov = lambda p: [{"page_no": p, "bbox": {}, "charspan": [0, 1]}]
    return {
        "schema_name": "DoclingDocument",
        "body": {"children": [{"$ref": "#/texts/0"}, {"$ref": "#/texts/1"}, {"$ref": "#/texts/2"},
                              {"$ref": "#/texts/3"}, {"$ref": "#/tables/0"}, {"$ref": "#/groups/0"}]},
        "texts": [
            {"label": "page_header", "text": "Guild rules - draft 3", "prov": prov(1)},
            {"label": "title", "text": "Guild rules", "prov": prov(1)},
            {"label": "section_header", "level": 1, "text": "Rule 4: Wardens", "prov": prov(1)},
            {"label": "text", "text": "Wardens are chosen each spring.", "prov": prov(1)},
            {"label": "caption", "text": "Table 2: Warden posts", "prov": prov(1)},
            {"label": "list_item", "marker": "-", "text": "Posts are filled by lot.", "prov": prov(1)},
        ],
        "tables": [{"label": "table", "prov": prov(1), "captions": [{"$ref": "#/texts/4"}],
                    "data": {"grid": [[{"text": "Post"}, {"text": "Count"}], [{"text": "Warden"}, {"text": "7"}]]}}],
        "groups": [{"label": "list", "children": [{"$ref": "#/texts/5"}]}],
        "pictures": [],
        "pages": {"1": {}, "2": {}},
    }


def test_docling_output_keeps_headings_tables_and_captions():
    parsed = parsers.docling_to_parsed(_docling_doc(), total=2)
    page1, page2 = parsed.text.split("\f")
    assert parsed.parser == "docling" and parsed.page_count == 2 and page2 == ""
    assert "Guild rules - draft 3" not in parsed.text                       # running page header left out
    assert page1.index("# Guild rules") < page1.index("## Rule 4: Wardens") < page1.index("Wardens are chosen")
    assert "Table 2: Warden posts\n\n| Post | Count |" in page1             # caption directly before its table
    assert page1.count("Table 2: Warden posts") == 1 and "- Posts are filled by lot." in page1
    table = next(e for e in parsed.elements if e["kind"] == "table")
    assert table["section_path"] == ["Guild rules", "Rule 4: Wardens"] and table["page"] == 1
    assert next(e for e in parsed.elements if e["kind"] == "heading")["content"] == "Guild rules"


def test_pdf_falls_back_to_the_text_layer_when_docling_is_down(monkeypatch):
    monkeypatch.setattr(parsers, "DOCLING_URL", "http://127.0.0.1:9")      # nothing listens there
    parsed = parsers.parse(_pdf_with_text("Annual report of the community trust"), "report.pdf")
    assert parsed.parser == "pypdfium2" and "Annual report of the community trust" in parsed.text
    assert any("Read without layout (Docling" in w for w in parsed.warnings)


def test_long_pdfs_skip_docling(monkeypatch):
    monkeypatch.setattr(parsers, "DOCLING_URL", "http://docling.invalid")
    monkeypatch.setattr(parsers, "DOCLING_MAX_PAGES", 0)
    called = []
    monkeypatch.setattr(parsers, "_pdf_docling", lambda *a: called.append(1))
    parsed = parsers.parse(_pdf_with_text("Annual report of the community trust"), "report.pdf")
    assert not called and parsed.parser == "pypdfium2" and "DOCLING_MAX_PAGES" in parsed.warnings[-1]


def test_scanned_pdfs_skip_docling(monkeypatch):
    """A PDF whose pages are mostly images has no layout for Docling (its OCR is off): Tesseract reads it as before."""
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (600, 800), "white").save(buf, format="PDF")
    monkeypatch.setattr(parsers, "DOCLING_URL", "http://docling.invalid")
    called = []
    monkeypatch.setattr(parsers, "_pdf_docling", lambda *a: called.append(1))
    parsed = parsers.parse(buf.getvalue(), "scan.pdf")
    assert not called and parsed.parser.startswith("pypdfium2") and not parsed.warnings
