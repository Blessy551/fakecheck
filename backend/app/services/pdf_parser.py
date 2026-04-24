"""
pdf_parser.py — PDF text extraction using pdfplumber.
"""

import io

import pdfplumber


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract plain text from a PDF given its raw bytes.

    Args:
        file_bytes: Raw bytes of the uploaded PDF file.

    Returns:
        Combined text from all pages as a single string.

    Raises:
        ValueError: If the extracted text is empty or under 50 characters
                    (indicates a scanned / image-based PDF).
    """
    text_parts: list[str] = []

    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text.strip())

    combined = " ".join(text_parts).strip()

    if len(combined) < 50:
        raise ValueError(
            "PDF appears to be scanned or image-based. "
            "Please paste the article text manually into the text field."
        )

    return combined
