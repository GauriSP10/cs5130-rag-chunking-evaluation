
import sys
from pathlib import Path

from src.chunking.common import load_document


if __name__ == "__main__":
    source = sys.argv[1]

    path = Path("data/processed") / source

    _, text = load_document(path)

    print(text)
