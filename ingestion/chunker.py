
from transformers import AutoTokenizer
from ingestion.text_cleaner import clean_text


# Use the tokenizer associated with our embedding model
MODEL_NAME = "BAAI/bge-base-en-v1.5"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def chunk_pages(pages, chunk_size=450, overlap=75):
    """
    Divide extracted PDF pages into overlapping token chunks.

    Each chunk preserves its document name and page number.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    all_chunks = []

    step_size = chunk_size - overlap

    for page in pages:

        # Clean the extracted page text
        text = clean_text(page["text"])

        if not text:
            continue

        # Convert text into tokens
        tokens = tokenizer.encode(
            text,
            add_special_tokens=False
        )

        chunk_index = 0

        # Create overlapping chunks
        for start in range(0, len(tokens), step_size):

            end = start + chunk_size

            chunk_tokens = tokens[start:end]

            if not chunk_tokens:
                break

            # Convert tokens back into readable text
            chunk_text = tokenizer.decode(
                chunk_tokens,
                skip_special_tokens=True
            )

            chunk = {
                "chunk_id": (
                    f"{page['document_name']}_"
                    f"page_{page['page_number']}_"
                    f"chunk_{chunk_index}"
                ),
                "document_name": page["document_name"],
                "page_number": page["page_number"],
                "text": chunk_text,
                "token_count": len(chunk_tokens)
            }

            all_chunks.append(chunk)

            chunk_index += 1

            # Stop after processing the final token
            if end >= len(tokens):
                break

    return all_chunks
