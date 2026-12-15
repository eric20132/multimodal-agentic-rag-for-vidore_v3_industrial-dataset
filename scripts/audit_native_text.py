"""List empty-text pages and render labeled contact sheets for manual review."""

import argparse
import csv
import json
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAGE_FIELDS = ["corpus_id", "doc_id", "file_name", "page_number_in_doc"]
SHEET_SIZE = 20


def find_empty_pages(input_dir: Path) -> list[dict]:
    """Select pages whose extracted text contains only whitespace or is empty."""
    paths = sorted(input_dir.glob("*.jsonl"))
    if not paths:
        raise ValueError(f"No JSONL files found in {input_dir}")
    pages = []
    seen = set()
    for path in paths:
        with path.open(encoding="utf-8") as source:
            for line in source:
                record = json.loads(line)
                if record["corpus_id"] in seen:
                    raise ValueError(f"Duplicate corpus_id: {record['corpus_id']}")
                seen.add(record["corpus_id"])
                if not record["text"].strip():
                    pages.append({key: record[key] for key in PAGE_FIELDS})
    return pages


def render_contact_sheets(pages: list[dict], pdf_dir: Path, output_dir: Path) -> list[Path]:
    """Render original pages; sheet labels distinguish page index from reader page."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sheet_paths = []
    cell_width, cell_height = 280, 360
    for start in range(0, len(pages), SHEET_SIZE):
        batch = pages[start:start + SHEET_SIZE]
        rows = (len(batch) + 3) // 4
        sheet = Image.new("RGB", (cell_width * 4, cell_height * rows), "#e8e8e8")
        draw = ImageDraw.Draw(sheet)
        for index, record in enumerate(batch):
            page_index = record["page_number_in_doc"]
            with pymupdf.open(pdf_dir / record["file_name"]) as pdf:
                # Render first, then scale for overview. Keep a larger PNG for inspection.
                pixmap = pdf[page_index].get_pixmap(dpi=110, colorspace=pymupdf.csRGB, alpha=False)
            image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
            image.save(output_dir / f"corpus_{record['corpus_id']}.png")
            image.thumbnail((260, 296))
            x, y = (index % 4) * cell_width, (index // 4) * cell_height
            sheet.paste(image, (x + (cell_width - image.width) // 2, y + 5))
            draw.text((x + 8, y + 305), f"Corpus {record['corpus_id']} | PDF page {page_index + 1}", fill="black")
            draw.text((x + 8, y + 321), f"Index {page_index} | {record['doc_id']}", fill="black")
            draw.text((x + 8, y + 337), "Empty extracted text; visual status unreviewed", fill="black")
        sheet_path = output_dir / f"sheet_{len(sheet_paths) + 1:03d}.png"
        sheet.save(sheet_path)
        sheet_paths.append(sheet_path)
        print("Saved:", sheet_path)
    return sheet_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "data/processed/native_text")
    parser.add_argument("--pdf-dir", type=Path, default=PROJECT_ROOT / "data/vidore_v3_industrial/pdfs")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data/previews/empty_text_audit")
    parser.add_argument("--csv-path", type=Path, default=PROJECT_ROOT / "data/processed/empty_text_pages.csv")
    args = parser.parse_args()

    pages = find_empty_pages(args.input_dir)
    args.csv_path.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=PAGE_FIELDS)
        writer.writeheader()
        writer.writerows(pages)
    sheets = render_contact_sheets(pages, args.pdf_dir, args.output_dir)
    # List only this run's sheets; old generated images are not audit results.
    (args.output_dir / "sheets.txt").write_text(
        "".join(f"{path.name}\n" for path in sheets), encoding="utf-8"
    )
    print("Empty-text pages:", len(pages))
    print("Contact sheets:", len(sheets))
    print("Inventory:", args.csv_path)
    print("Review sheet images, then open corpus_<id>.png for detail. No OCR or classification was performed.")


if __name__ == "__main__":
    main()
