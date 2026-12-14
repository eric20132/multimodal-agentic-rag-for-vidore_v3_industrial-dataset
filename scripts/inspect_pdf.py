"""Compare plain text and positioned text blocks from one PDF page."""

from pathlib import Path

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = (
    PROJECT_ROOT
    / "data/vidore_v3_industrial/pdfs/AFD-100607-009.pdf"
)
PAGE_INDEX = 23


def main() -> None:
    with pymupdf.open(PDF_PATH) as pdf:
        page = pdf[PAGE_INDEX]
        text = page.get_text("text")
        blocks = page.get_text("blocks")

    print("PDF:", PDF_PATH.name)
    print("Page index:", PAGE_INDEX)
    print("Non-whitespace character count:", len(text.strip()))
    print("\nExtracted text:")
    print(text)

    print("\nExtracted blocks:", len(blocks))
    for block in blocks:
        x0, y0, x1, y1, content, block_number, block_type = block
        print(f"\nBlock {block_number} | type={block_type}")
        print(f"Bounds (points): ({x0:.1f}, {y0:.1f}, {x1:.1f}, {y1:.1f})")
        print(content)


if __name__ == "__main__":
    main()
