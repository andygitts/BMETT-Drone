"""Shared test helpers.

The scripts/ folder isn't a Python package, so we add it to the import path
here. Then tests can simply `import merge_datasets` and `import check_dataset`.
"""

import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.fixture
def make_image():
    """Create a small solid-colour image file and return its path."""

    def _make(path: Path, width: int = 100, height: int = 50, colour=(255, 255, 255)) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (width, height), colour).save(path)
        return path

    return _make


@pytest.fixture
def write_text():
    """Write a text file, creating folders as needed."""

    def _write(path: Path, content: str) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    return _write
