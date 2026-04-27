from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run_step(name: str, command: list[str]) -> None:
    print(f"\n== {name} ==")
    result = subprocess.run(command, cwd=ROOT)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def main() -> None:
    python = sys.executable

    run_step("Compile Python files", [python, "-m", "compileall", "main.py", "deepgas", "scripts"])
    run_step("Generate synthetic video", [python, "scripts/generate_synthetic_video.py"])
    run_step("Run smoke test", [python, "scripts/smoke_test.py"])
    run_step(
        "Analyze synthetic video",
        [python, "scripts/analyze_video.py", "--source", "samples/synthetic-leak.mp4"],
    )
    run_step(
        "Run pipeline headless",
        [
            python,
            "main.py",
            "--config",
            "config/default.yaml",
            "--source",
            "samples/synthetic-leak.mp4",
            "--headless",
        ],
    )

    print("\nDeepGas dev check passed.")


if __name__ == "__main__":
    main()

