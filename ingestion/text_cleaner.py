
import re
import unicodedata


def clean_text(text):
    """
    Clean extracted PDF text while preserving
    meaningful paragraph structure.
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    # Normalize Unicode characters
    text = unicodedata.normalize("NFKC", text)

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove unwanted control characters
    text = "".join(
        char for char in text
        if char == "\n" or char == "\t"
        or unicodedata.category(char)[0] != "C"
    )

    # Join words split by hyphens across lines
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    # Remove unnecessary spaces within lines
    lines = text.split("\n")
    cleaned_lines = [
        re.sub(r"[ \t]+", " ", line).strip()
        for line in lines
    ]

    text = "\n".join(cleaned_lines)

    # Limit excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
