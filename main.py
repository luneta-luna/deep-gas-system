from __future__ import annotations

import argparse
import logging

from deepgas.config import load_config
from deepgas.pipeline import DeepGasPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DeepGas thermal leak detection MVP")
    parser.add_argument(
        "--config",
        default="config/default.yaml",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Camera index or video path. Overrides input.source from config.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without an OpenCV preview window.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    args = parse_args()
    config = load_config(args.config)

    if args.source is not None:
        config.input.source = args.source

    if args.headless:
        config.ui.preview = False

    pipeline = DeepGasPipeline(config)
    pipeline.run()


if __name__ == "__main__":
    main()

