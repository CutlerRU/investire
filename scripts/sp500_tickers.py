import argparse
import sys
from pathlib import Path

import requests
import urllib3
from bs4 import BeautifulSoup

# Ensure the root directory is in the python path
sys.path.append(str(Path(__file__).parent.parent))


WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def parse_args():
    parser = argparse.ArgumentParser(description="Fetch and pin the current S&P 500 ticker list.")
    parser.add_argument(
        "--output",
        default="storage/universes/sp500_tickers.txt",
        help="Path to write the newline-delimited S&P 500 ticker file.",
    )
    return parser.parse_args()


def fetch_sp500_symbols() -> list[str]:
    response = requests.get(
        WIKI_URL,
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=30,
        verify=False,
    )
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    table = soup.find("table", {"id": "constituents"})
    if table is None:
        raise ValueError("Could not find the S&P 500 constituents table on Wikipedia.")

    symbols: list[str] = []
    for row in table.find_all("tr")[1:]:
        cells = row.find_all("td")
        if not cells:
            continue
        symbols.append(cells[0].get_text(strip=True).replace(".", "-"))

    if not symbols:
        raise ValueError("No S&P 500 symbols were parsed from the source page.")

    return symbols


def main():
    args = parse_args()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    symbols = fetch_sp500_symbols()
    contents = [
        "# Pinned S&P 500 ticker universe generated from Wikipedia.",
        "# One symbol per line. Dot tickers are normalized to Yahoo-style hyphens.",
        *symbols,
        "",
    ]
    output_path.write_text("\n".join(contents), encoding="utf-8")
    print(f"Wrote {len(symbols)} symbols to {output_path}")


if __name__ == "__main__":
    main()
