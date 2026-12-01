
import pymupdf
from pathlib import Path


def extract_pdf(pdf_path):
    """
    Extract text from every page of a PDF.

    Args:
        pdf_path: Path to the PDF document.

    Returns:
        A list of dictionaries containing page text
        and document metadata.
    """

    pdf_path = Path(pdf_path)

    # Check whether the PDF exists
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    # Check whether the file is actually a PDF
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    extracted_pages = []

    try:
        # Open the PDF document
        with pymupdf.open(pdf_path) as pdf:

            # Check whether the PDF is password protected
            if pdf.needs_pass:
                raise ValueError(
                    "This PDF requires a password."
                )

            # Check whether the PDF has pages
            if len(pdf) == 0:
                raise ValueError("The PDF contains no pages.")

            # Iterate through every page
            for page_index, page in enumerate(pdf):

                # Extract text from the current page
                text = page.get_text("text")

              

                # Store page information
                page_data = {
                    "document_name": pdf_path.name,
                    "page_number": page_index + 1,
                    "text": text,
                    "is_empty": not bool(text)
                }

                extracted_pages.append(page_data)

    except (FileNotFoundError, ValueError):
        raise

    except Exception as error:
        raise RuntimeError(
            f"Error processing {pdf_path.name}: {error}"
        ) from error

    return extracted_pages


def extract_multiple_pdfs(pdf_paths):
    """
    Extract text from multiple PDF documents.
    """

    all_pages = []

    for pdf_path in pdf_paths:
        pages = extract_pdf(pdf_path)
        all_pages.extend(pages)

    return all_pages
