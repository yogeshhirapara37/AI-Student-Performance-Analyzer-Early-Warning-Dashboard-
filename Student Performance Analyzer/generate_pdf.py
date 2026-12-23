
import os
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph,
    Preformatted, Spacer, PageBreak
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm

PROJECT_FOLDER = "."
OUTPUT_PDF = "Complete_Python_Project.pdf"

IGNORE_FOLDERS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules"
}

doc = SimpleDocTemplate(
    OUTPUT_PDF,
    pagesize=A4,
    rightMargin=12*mm,
    leftMargin=12*mm,
    topMargin=12*mm,
    bottomMargin=12*mm
)

styles = getSampleStyleSheet()
story = []

story.append(Paragraph(
    "Complete Python Project Source Code",
    styles["Title"]
))
story.append(Spacer(1, 20))

for root, dirs, files in os.walk(PROJECT_FOLDER):

    dirs[:] = [
        d for d in dirs if d not in IGNORE_FOLDERS
    ]

    for filename in sorted(files):

        if filename == os.path.basename(__file__):
            continue

        filepath = os.path.join(root, filename)

        try:
            with open(filepath, "r", encoding="utf-8") as file:
                code = file.read()

            relative_path = os.path.relpath(
                filepath, PROJECT_FOLDER
            )

            story.append(Paragraph(
                relative_path,
                styles["Heading2"]
            ))

            story.append(Preformatted(
                code,
                styles["Code"],
                maxLineLength=100
            ))

            story.append(Spacer(1, 15))

        except (UnicodeDecodeError, PermissionError, OSError):
            print("Skipped:", filepath)

doc.build(story)

print("PDF successfully created!")
print("File:", OUTPUT_PDF)
