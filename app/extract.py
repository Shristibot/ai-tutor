
import re
import pymupdf

NOISE = re.compile(
    r"^(Reprint \d{4}-\d{2}|SCIENCE|SOUND|OUND|\d{1,3})$",
    re.I
)


def _dedupe_lines(text: str) -> str:
    """Remove repeated consecutive lines and page noise."""
    out = []

    for ln in (l.strip() for l in text.splitlines()):
        if not ln or NOISE.match(ln):
            continue

        if out and ln == out[-1]:
            continue

        out.append(ln)

    return "\n".join(out)


def extract_pages(pdf_path: str):
    """Return list of {"page": int, "text": str}."""

    try:
        doc = pymupdf.open(pdf_path)
    except Exception as e:
        raise ValueError(f"Not a valid PDF: {e}")

    if doc.page_count == 0:
        raise ValueError("PDF has no pages")

    pages = []

    for i, page in enumerate(doc, start=1):

        mid = page.rect.width / 2

        blocks = [
            b for b in page.get_text("blocks")
            if b[6] == 0
        ]

        # Reading order: left column first, then right column.
        def key(b):
            col = 0 if b[0] < mid - 20 else 1
            return (col, round(b[1]), b[0])

        # Sort blocks using the key function.
        blocks.sort(key=key)

        # Combine the sorted blocks into one text string.
        text = "\n".join(b[4] for b in blocks)

        # Remove repeated lines and unwanted page information.
        text = _dedupe_lines(text)

        if text:
            pages.append({
                "page": i,
                "text": text
            })

    total_chars = sum(len(p["text"]) for p in pages)

    if total_chars < 200:
        raise ValueError(
            "No extractable text (scanned PDF?). OCR is not supported."
        )

    return pages
