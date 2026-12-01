
from ingestion.pdf_loader import extract_pdf


pdf_path = "data/sample_documents/sample.pdf"

pages = extract_pdf(pdf_path)

print("\nPDF EXTRACTION RESULTS")
print("----------------------")

print("Total pages:", len(pages))

for page in pages:
    print("\nDocument:", page["document_name"])
    print("Page:", page["page_number"])
    print("Empty:", page["is_empty"])
    print("Extracted text:", page["text"][:300])

from ingestion.text_cleaner import clean_text

sample_text = """
    Artificial   Intelligence

    is transforming
    the world of technology.
"""

cleaned_text = clean_text(sample_text)

print("\nCLEANED TEXT")
print("------------")
print(cleaned_text)

from ingestion.chunker import chunk_pages

# Use the pages already extracted earlier
chunks = chunk_pages(
    pages,
    chunk_size=450,
    overlap=75
)

print("\nCHUNKING RESULTS")
print("----------------")

print("Total chunks:", len(chunks))

for chunk in chunks[:3]:
    print("\nChunk ID:", chunk["chunk_id"])
    print("Document:", chunk["document_name"])
    print("Page:", chunk["page_number"])
    print("Token count:", chunk["token_count"])
    print("Text:", chunk["text"][:200])
