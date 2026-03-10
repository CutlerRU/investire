"""Minimal Python 3.13 compatibility shim for libraries that still import imghdr.

This project only uses text-only LLM calls, so a tiny subset is sufficient.
"""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO


def what(file: str | bytes | Path | BinaryIO, h: bytes | None = None) -> str | None:
    if h is None:
        try:
            if hasattr(file, "read"):
                pos = file.tell()
                h = file.read(32)
                file.seek(pos)
            else:
                with open(file, "rb") as fh:
                    h = fh.read(32)
        except Exception:
            return None

    if not h:
        return None

    if h.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if h.startswith(b"\xff\xd8"):
        return "jpeg"
    if h.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if h.startswith(b"RIFF") and b"WEBP" in h[:16]:
        return "webp"
    return None
