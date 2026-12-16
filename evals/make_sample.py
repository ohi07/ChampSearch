"""Generate a tiny fictitious corpus and page labels; not a quality benchmark."""

import argparse
import hashlib
import json
from pathlib import Path

from reportlab.pdfgen.canvas import Canvas

SITES = [
    ("Harbor", "Orchid", 48),
    ("Hill", "Juniper", 31),
    ("Garden", "Maple", 65),
    ("Lake", "Cedar", 73),
    ("Market", "Pine", 57),
    ("Bridge", "Birch", 22),
]


def make(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    pdf = folder / "sites.pdf"
    labels = folder / "golden.jsonl"
    if pdf.exists() or labels.exists():
        raise FileExistsError("Choose a new directory; sample files already exist")
    canvas = Canvas(str(pdf), pagesize=(540, 230), invariant=1)
    canvas.setTitle("ChampSearch synthetic site register")
    for page, (site, project, count) in enumerate(SITES, 1):
        canvas.setFillColorRGB(0.1, 0.33, 0.37)
        canvas.setFont("Helvetica-Bold", 11)
        canvas.drawString(32, 196, "FICTIONAL SITE REGISTER   /   2025")
        canvas.drawRightString(505, 196, f"{page} / {len(SITES)}")
        canvas.setFillColorRGB(0.08, 0.14, 0.22)
        canvas.setFont("Helvetica-Bold", 24)
        canvas.drawString(32, 145, f"{site} branch")
        canvas.setFont("Helvetica", 15)
        canvas.drawString(32, 104, f"The {site} branch manages Project {project}.")
        canvas.drawString(32, 76, f"Project {project} installed {count} sensors in 2025.")
        canvas.showPage()
    canvas.save()
    doc_id = hashlib.sha256(pdf.read_bytes()).hexdigest()
    questions = [
        (f"How many sensors did Project {name} install in 2025?", [i])
        for i, (_, name, _) in enumerate(SITES, 1)
    ]
    questions.append(("Which projects do Harbor and Lake manage?", [1, 4]))
    with labels.open("x", encoding="utf-8") as file:
        for question, pages in questions:
            item = {
                "question": question,
                "relevant": [{"doc_id": doc_id, "page": p} for p in pages],
            }
            file.write(json.dumps(item) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    make(parser.parse_args().directory)
