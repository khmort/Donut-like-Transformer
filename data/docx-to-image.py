import subprocess
import fitz
import os


docx_folder = "data/docxs"
pdf_folder = "data/pdfs"
image_folder = "data/images"
content_folder = "data/contents"

# 1. Convert DOCX to PDF using libreoffice
print("-Convert DOCX to PDF-")
pure_names = []
for file in os.listdir(docx_folder):
    print(f"+ {file}")
    pure_name = file[:file.rfind('.')]
    pure_names.append(pure_name)
    subprocess.run([
        "libreoffice",
        "--headless",
        "--convert-to", "pdf",
        f"{docx_folder}/{file}",
        "--outdir", pdf_folder
    ])

# 2. Convert PDF to PNG using fitz
print("-Convert PDF to PNG-")
for pure in pure_names:
    doc = fitz.open(pdf_folder + "/" + pure + ".pdf")
    if len(doc) > 1:
        print(f"- ignore {pure}.pdf because it has more than 1 page.")
        continue
    for page in doc:
        pix = page.get_pixmap(dpi=150)
        pix.save(f"{image_folder}/{pure}.png")

# 3. Ectract document.xml from docx
print("-Ectract document.xml-")
for pure in pure_names:

    subprocess.run([
        "cp",
        f"{docx_folder}/{pure}.docx",
        f"{content_folder}/{pure}.zip"
    ])

    zip_path = f"{content_folder}/{pure}.zip"
    subprocess.run([
        "unzip",
        zip_path,
        "-d",
        f"{content_folder}/{pure}"
    ])
    
    subprocess.run([
        "rm",
        zip_path
    ])

    subprocess.run([
        "cp",
        f"{content_folder}/{pure}/word/document.xml",
        f"{content_folder}/{pure}.xml"
    ])

    subprocess.run([
        "rm",
        "-r",
        f"{content_folder}/{pure}"
    ])