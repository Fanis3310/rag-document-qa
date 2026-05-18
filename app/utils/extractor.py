"""PDF and TXT text extraction utilities."""
import fitz
import io


def extract_text_from_pdf(file) -> str:
    """Extract text from PDF file."""
    doc = fitz.open(stream=file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text() + "\n\n"
    doc.close()
    return text


def extract_text_from_txt(file) -> str:
    """Extract text from TXT file."""
    return file.read().decode("utf-8")


def extract_text(file) -> str:
    """Extract text from file based on type."""
    if file.type == "application/pdf" or file.name.endswith(".pdf"):
        return extract_text_from_pdf(file)
    else:
        return extract_text_from_txt(file)