import argparse
import json
import sys
from pathlib import Path

# Ensure the root directory is in the python path
sys.path.append(str(Path(__file__).parent.parent))

from core.ml.dataset_builder import DatasetBuildConfig, DEFAULT_UNIVERSE, MarketDatasetBuilder
from core.ml.universe_loader import load_ticker_universe, normalize_tickers


def parse_args():
    parser = argparse.ArgumentParser(description="Build a historical market dataset for ML training.")
    parser.add_argument("--start-date", required=True, help="Dataset start date (YYYY-MM-DD).")
    parser.add_argument("--end-date", required=True, help="Dataset end date (YYYY-MM-DD).")
    parser.add_argument(
        "--tickers",
        nargs="*",
        help="Explicit ticker universe override. If omitted, tickers are loaded from --universe-file.",
    )
    parser.add_argument(
        "--universe-file",
        default="storage/universes/tracked_tickers.txt",
        help="Path to a newline-delimited ticker universe file.",
    )
    parser.add_argument(
        "--output",
        default="storage/datasets/market_features.csv",
        help="Output dataset path (.csv or .parquet).",
    )
    parser.add_argument(
        "--skip-event-features",
        action="store_true",
        help="Build a faster technical-only dataset without news/event features.",
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=25,
        help="How often to print per-date event feature progress.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.tickers:
        tickers = normalize_tickers(args.tickers)
    else:
        try:
            tickers = load_ticker_universe(args.universe_file)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[dataset] {exc}. Falling back to built-in universe of {len(DEFAULT_UNIVERSE)} tickers.")
            tickers = normalize_tickers(DEFAULT_UNIVERSE)

    builder = MarketDatasetBuilder()
    dataset = builder.build_dataset(
        tickers=tickers,
        config=DatasetBuildConfig(
            start_date=args.start_date,
            end_date=args.end_date,
            include_event_features=not args.skip_event_features,
            progress_interval=args.progress_interval,
        ),
        output_path=args.output,
    )

    print(
        json.dumps(
            {
                "rows": int(len(dataset)),
                "tickers": sorted(dataset["ticker"].unique().tolist()) if not dataset.empty else [],
                "universe_size": len(tickers),
                "universe_source": args.universe_file if not args.tickers else "cli --tickers",
                "output": args.output,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
