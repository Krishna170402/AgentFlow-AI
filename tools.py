
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"


# Calculator Tools

def add(a: int, b: int) -> int:
    """Add two integers."""
    return int(str(a)) + int(str(b))


def subtract(a: int, b: int) -> int:
    """Subtract two integers."""
    return int(str(a)) - int(str(b))


def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return int(str(a)) * int(str(b))


def divide(a: float, b: float) -> float:
    """Divide two numbers."""

    if float(b) == 0:
        raise ValueError("Cannot divide by zero")

    return float(a) / float(b)


# File Reader Tool

def read_file(filename: str) -> str:
    """Read a text file from the data folder."""

    file_path = (DATA_DIR / filename).resolve()

    # Folder validation
    if not file_path.is_relative_to(DATA_DIR.resolve()):
        raise ValueError("Access denied")

    # File type validation
    if file_path.suffix.lower() != ".txt":
        raise ValueError("Only text files are allowed")

    # File existence validation
    if not file_path.is_file():
        raise FileNotFoundError("File not found")

    # File size validation
    if file_path.stat().st_size > 10000:
        raise ValueError("File is too large")

    return file_path.read_text(encoding="utf-8")
