# DeepGas

DeepGas is an industrial monitoring system for early gas-leak detection using thermal computer vision, risk-zone analysis, telemetry, and incident reporting.

The system processes camera or video streams, detects moving thermal anomalies, estimates event severity, tracks virtual risk zones, and produces audit-ready engineering reports after each run.

## Purpose

DeepGas is designed for environments where early leak detection, operational safety, and environmental monitoring are critical:

- oil and gas facilities
- refineries
- chemical plants
- storage areas
- industrial production lines
- research and validation labs

The current implementation focuses on the software pipeline: frame acquisition, anomaly detection, event classification, dashboard monitoring, data export, and historical incident tracking.

## Capabilities

- Thermal/video frame acquisition with OpenCV
- Background subtraction for dynamic anomaly detection
- Optical-flow analysis for movement estimation
- Virtual geofencing for risk-zone escalation
- Moving-average smoothing for alert stability
- Real-time dashboard for engineering monitoring
- Optional MQTT telemetry using Paho MQTT
- YAML-based configuration
- Markdown, JSONL, CSV, JSON, and chart-based reporting
- Archived run history for traceability

## Architecture

```text
deep-gas-system/
  config/
    default.yaml              Runtime, detection, telemetry, and reporting settings

  deepgas/
    alerting.py               Alert data model and severity helpers
    config.py                 YAML configuration loader
    detection.py              Computer vision detection pipeline
    geofence.py               Virtual risk-zone evaluation
    pipeline.py               Main runtime orchestration
    reporting.py              Reports, charts, exports, and run archives
    telemetry.py              MQTT telemetry publisher

  scripts/
    analyze_video.py          Headless video analysis utility
    dev_check.py              Full local validation command
    generate_synthetic_video.py
                              Thermal test-video generator for development
    smoke_test.py             Fast detector validation

  samples/
    synthetic-leak.mp4        Local generated test video

  reports/
    latest_report.md          Latest engineering report
    latest_events.jsonl       Latest raw event log
    latest_events.csv         Latest spreadsheet export
    latest_summary.json       Latest run summary
    latest_charts/            Latest generated charts
    runs/                     Archived runs by timestamp

  cpp/
    README.md                 Reserved for future C++ processing core

  dashboard.py                Local engineering dashboard
  main.py                     Command-line pipeline entry point
  requirements.txt            Python dependencies
```

## Installation

Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running The Pipeline

Run with the default camera configured in `config/default.yaml`:

```powershell
python main.py --config config/default.yaml
```

Run with a video file:

```powershell
python main.py --config config/default.yaml --source samples/synthetic-leak.mp4
```

Run without an OpenCV preview window:

```powershell
python main.py --config config/default.yaml --source samples/synthetic-leak.mp4 --headless
```

## Dashboard

Start the local engineering dashboard:

```powershell
python dashboard.py --source samples/synthetic-leak.mp4
```

Open:

```text
http://127.0.0.1:8000
```

The dashboard displays the processed stream, current severity, alert count, detected area, centroid, optical-flow magnitude, risk-zone contact, recent events, charts, and the latest English incident report.

## Reporting

Each pipeline run generates the latest outputs:

- `reports/latest_report.md`
- `reports/latest_events.jsonl`
- `reports/latest_events.csv`
- `reports/latest_summary.json`
- `reports/latest_charts/`

Each run is also archived under:

```text
reports/runs/<timestamp>/
  report.md
  events.jsonl
  events.csv
  summary.json
  charts/
```

The archive is intended for engineering review, compliance evidence, post-incident analysis, and integration with external analytics tools.

## Validation Tools

Run the full local validation flow:

```powershell
python scripts/dev_check.py
```

Run a fast detector smoke test:

```powershell
python scripts/smoke_test.py
```

Analyze a video without opening a preview window:

```powershell
python scripts/analyze_video.py --source samples/synthetic-leak.mp4
```

## Test Video Generation

The project includes a thermal test-video generator for repeatable development and calibration.

Generate a default test video:

```powershell
python scripts/generate_synthetic_video.py
```

Generate a different scenario:

```powershell
python scripts/generate_synthetic_video.py --output samples/test-run-01.mp4 --seed 18 --leak-start 70 --frames 260
python main.py --config config/default.yaml --source samples/test-run-01.mp4 --headless
```

Useful parameters:

- `--seed`: changes the generated thermal noise and plume pattern
- `--leak-start`: changes when the leak starts
- `--frames`: changes video duration
- `--fps`: changes frame rate
- `--output`: changes output path
- `--colorize`: creates a presentation-oriented colorized video

## Configuration

Edit [config/default.yaml](config/default.yaml) to change:

- input source, resolution, and frame rate
- detection thresholds
- severity limits
- geofence polygons
- MQTT broker settings
- dashboard preview behavior
- reporting and archive paths

## Roadmap

- Integrate real thermal camera sources
- Add calibration profiles for microbolometers and thermopile arrays
- Add C++20/OpenCV acceleration for low-latency processing
- Add SocketCAN support for vehicle and factory environments
- Add MQTT broker deployment examples
- Add historical dashboard views
- Add test coverage for detection and reporting components
- Validate against real-world thermal datasets
