from __future__ import annotations

from pathlib import Path
from typing import Iterable, List


def load_ticker_universe(path: str | Path) -> List[str]:
    universe_path = Path(path)
    if not universe_path.exists():
        raise FileNotFoundError(f"Ticker universe file not found: {universe_path}")

    tickers: list[str] = []
    seen: set[str] = set()

    for raw_line in universe_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        ticker = line.upper()
        if ticker in seen:
            continue

        seen.add(ticker)
        tickers.append(ticker)

    if not tickers:
        raise ValueError(f"No tickers found in universe file: {universe_path}")

    return tickers


def normalize_tickers(tickers: Iterable[str]) -> List[str]:
    normalized: list[str] = []
    seen: set[str] = set()

    for ticker in tickers:
        cleaned = (ticker or "").strip().upper()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        normalized.append(cleaned)

    return normalized
