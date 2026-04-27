from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a synthetic DeepGas thermal leak video.")
    parser.add_argument("--output", default="samples/synthetic-leak.mp4", help="Output video path.")
    parser.add_argument("--frames", type=int, default=220, help="Number of frames to generate.")
    parser.add_argument("--width", type=int, default=640, help="Video width.")
    parser.add_argument("--height", type=int, default=480, help="Video height.")
    parser.add_argument("--fps", type=int, default=20, help="Video frames per second.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for reproducible noise.")
    parser.add_argument("--leak-start", type=int, default=45, help="Frame where the synthetic leak starts.")
    parser.add_argument(
        "--colorize",
        action="store_true",
        help="Save with an inferno color map for presentations instead of raw grayscale BGR.",
    )
    return parser.parse_args()


def draw_factory_scene(frame: np.ndarray) -> None:
    cv2.rectangle(frame, (0, 400), (640, 480), 42, -1)
    cv2.rectangle(frame, (54, 112), (122, 390), 70, -1)
    cv2.rectangle(frame, (470, 95), (548, 390), 66, -1)
    cv2.rectangle(frame, (96, 170), (520, 205), 92, -1)
    cv2.rectangle(frame, (95, 286), (575, 315), 84, -1)
    cv2.circle(frame, (180, 187), 30, 112, -1)
    cv2.circle(frame, (418, 300), 24, 105, -1)

    for x in range(145, 500, 70):
        cv2.line(frame, (x, 205), (x + 26, 286), 78, 4)

    cv2.putText(frame, "DEEPGAS THERMAL SIM", (28, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 120, 2)


def add_leak_cloud(
    frame: np.ndarray,
    index: int,
    total_frames: int,
    leak_start: int,
    rng: np.random.Generator,
) -> None:
    if index < leak_start:
        return

    progress = (index - leak_start) / max(1, total_frames - leak_start - 1)
    center_x = int(165 + 315 * progress)
    center_y = int(244 + 42 * np.sin(progress * np.pi * 1.3))
    radius_x = int(26 + 72 * progress)
    radius_y = int(18 + 46 * progress)

    cloud = np.zeros_like(frame, dtype=np.float32)
    yy, xx = np.indices(frame.shape)

    for layer in range(7):
        jitter_x = rng.normal(0, 14)
        jitter_y = rng.normal(0, 11)
        rx = radius_x * rng.uniform(0.55, 1.15)
        ry = radius_y * rng.uniform(0.55, 1.15)
        cx = center_x + jitter_x + layer * 4
        cy = center_y + jitter_y - layer * 2
        gaussian = np.exp(-(((xx - cx) ** 2) / (2 * rx**2) + ((yy - cy) ** 2) / (2 * ry**2)))
        cloud += gaussian * rng.uniform(34, 58)

    plume_tail = np.exp(-(((xx - (center_x - 52)) ** 2) / (2 * (radius_x * 1.5) ** 2)))
    plume_tail *= np.exp(-(((yy - (center_y + 10)) ** 2) / (2 * (radius_y * 0.8) ** 2)))
    cloud += plume_tail * 24

    frame[:] = np.clip(frame.astype(np.float32) + cloud, 0, 255).astype(np.uint8)


def add_sensor_noise(frame: np.ndarray, rng: np.random.Generator) -> None:
    noise = rng.normal(0, 2.7, frame.shape)
    horizontal_drift = np.linspace(-2, 3, frame.shape[1], dtype=np.float32)
    frame[:] = np.clip(frame.astype(np.float32) + noise + horizontal_drift, 0, 255).astype(np.uint8)


def colorize(gray: np.ndarray) -> np.ndarray:
    return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (args.width, args.height),
    )

    if not writer.isOpened():
        raise SystemExit(f"Unable to create video writer for {output}")

    for index in range(args.frames):
        gray = np.full((args.height, args.width), 34, dtype=np.uint8)
        draw_factory_scene(gray)
        add_leak_cloud(gray, index, args.frames, args.leak_start, rng)
        add_sensor_noise(gray, rng)
        frame = colorize(gray) if args.colorize else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        writer.write(frame)

    writer.release()
    print(f"Generated {output} ({args.frames} frames, {args.width}x{args.height}@{args.fps}fps)")


if __name__ == "__main__":
    main()
