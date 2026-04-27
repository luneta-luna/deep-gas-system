from __future__ import annotations

import argparse
import json
import logging
import threading
import time
from collections import Counter, deque
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2

from deepgas.alerting import LeakAlert, SEVERITY_ORDER
from deepgas.config import AppConfig, load_config
from deepgas.detection import ThermalLeakDetector
from deepgas.geofence import Geofence
from deepgas.reporting import ReportRecorder

LOGGER = logging.getLogger(__name__)


class DashboardState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.frame_jpeg: bytes | None = None
        self.status = "Starting"
        self.current_alert: dict[str, Any] | None = None
        self.events: deque[dict[str, Any]] = deque(maxlen=80)
        self.severity_counts: Counter[str] = Counter()
        self.zone_counts: Counter[str] = Counter()
        self.frames = 0
        self.alerts = 0
        self.max_severity = "none"
        self.last_report = ""
        self.last_report_path = ""
        self.running = True
        self.pass_number = 0

    def update_frame(self, frame_jpeg: bytes) -> None:
        with self.lock:
            self.frame_jpeg = frame_jpeg

    def update_alert(self, alert: LeakAlert | None) -> None:
        with self.lock:
            self.frames += 1
            if alert is None:
                self.status = "Normal" if self.alerts == 0 else self.status
                self.current_alert = None
                return

            event = asdict(alert)
            self.alerts += 1
            self.current_alert = event
            self.status = alert.severity.capitalize()
            self.events.appendleft(event)
            self.severity_counts[alert.severity] += 1
            for zone in alert.zones:
                self.zone_counts[zone] += 1
            if SEVERITY_ORDER[alert.severity] > SEVERITY_ORDER[self.max_severity]:
                self.max_severity = alert.severity

    def new_pass(self) -> None:
        with self.lock:
            self.pass_number += 1
            self.status = "Monitoring"
            self.current_alert = None
            self.events.clear()
            self.severity_counts.clear()
            self.zone_counts.clear()
            self.frames = 0
            self.alerts = 0
            self.max_severity = "none"

    def update_report(self, report_path: str) -> None:
        path = Path(report_path)
        with self.lock:
            self.last_report_path = report_path
            self.last_report = path.read_text(encoding="utf-8") if path.exists() else ""

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "status": self.status,
                "current_alert": self.current_alert,
                "events": list(self.events),
                "severity_counts": dict(self.severity_counts),
                "zone_counts": dict(self.zone_counts),
                "frames": self.frames,
                "alerts": self.alerts,
                "max_severity": self.max_severity,
                "last_report_path": self.last_report_path,
                "pass_number": self.pass_number,
            }


class DashboardProcessor(threading.Thread):
    def __init__(self, config: AppConfig, state: DashboardState, realtime: bool) -> None:
        super().__init__(daemon=True)
        self.config = config
        self.state = state
        self.realtime = realtime

    def run(self) -> None:
        while self.state.running:
            self._run_once()

    def _run_once(self) -> None:
        self.state.new_pass()
        geofence = Geofence(self.config.geofence)
        detector = ThermalLeakDetector(self.config.detection, geofence)
        reporter = ReportRecorder(self.config.reporting, self.config.input.source)
        capture = cv2.VideoCapture(self.config.input.source)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.input.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.input.height)
        capture.set(cv2.CAP_PROP_FPS, self.config.input.fps)

        if not capture.isOpened():
            LOGGER.error("Unable to open input source: %s", self.config.input.source)
            time.sleep(1)
            return

        frame_delay = 1 / max(1, self.config.input.fps)
        try:
            while self.state.running:
                started = time.monotonic()
                ok, frame = capture.read()
                if not ok:
                    break

                alert, mask = detector.detect(frame)
                if alert is not None:
                    reporter.record(alert)

                display = draw_debug(frame.copy(), mask, alert, geofence)
                ok, encoded = cv2.imencode(".jpg", display, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok:
                    self.state.update_frame(encoded.tobytes())
                self.state.update_alert(alert)

                if self.realtime:
                    elapsed = time.monotonic() - started
                    time.sleep(max(0.0, frame_delay - elapsed))
        finally:
            capture.release()
            reporter.close()
            self.state.update_report(self.config.reporting.report_path)


def draw_debug(frame, mask, alert: LeakAlert | None, geofence: Geofence):
    geofence.draw(frame)
    if alert:
        x, y, w, h = alert.bbox
        color = (0, 0, 255) if alert.severity == "emergency" else (0, 255, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.circle(frame, alert.centroid, 4, color, -1)
        cv2.putText(
            frame,
            f"{alert.severity.upper()} area={alert.area_px:.0f}",
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(frame, 0.82, mask_bgr, 0.18, 0)


def make_handler(state: DashboardState):
    class DashboardHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._send_html()
            elif parsed.path == "/stream":
                self._send_stream()
            elif parsed.path == "/api/state":
                self._send_json(state.snapshot())
            elif parsed.path == "/api/report":
                with state.lock:
                    report = state.last_report
                self._send_text(report or "Report is not available yet.", "text/plain; charset=utf-8")
            elif parsed.path == "/api/events":
                self._send_json({"events": state.snapshot()["events"]})
            elif parsed.path.startswith("/charts/"):
                self._send_chart(parsed.path.removeprefix("/charts/"))
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_html(self) -> None:
            self._send_text(INDEX_HTML, "text/html; charset=utf-8")

        def _send_json(self, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_text(self, text: str, content_type: str) -> None:
            body = text.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_chart(self, name: str) -> None:
            safe_name = Path(name).name
            path = Path("reports/latest_charts") / safe_name
            if not path.exists() or path.suffix.lower() != ".png":
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            body = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_stream(self) -> None:
            query = parse_qs(urlparse(self.path).query)
            boundary = query.get("boundary", ["frame"])[0]
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={boundary}")
            self.end_headers()

            while state.running:
                with state.lock:
                    frame = state.frame_jpeg
                if frame is None:
                    time.sleep(0.05)
                    continue

                try:
                    self.wfile.write(f"--{boundary}\r\n".encode("ascii"))
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii"))
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
                    time.sleep(0.04)
                except (BrokenPipeError, ConnectionResetError):
                    break

    return DashboardHandler


INDEX_HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>DeepGas Dashboard</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0f1113;
      --shell: #14181b;
      --panel: #191f23;
      --panel-2: #20282d;
      --panel-3: #111518;
      --text: #eef3f4;
      --muted: #9aa8ae;
      --soft: #c4cdd1;
      --line: #303b42;
      --ok: #43c98f;
      --warn: #f0bd49;
      --danger: #f25f5c;
      --blue: #67a9ff;
      --cyan: #45c4d8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: Segoe UI, system-ui, sans-serif;
    }
    header {
      min-height: 72px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 18px;
      padding: 12px 22px;
      border-bottom: 1px solid var(--line);
      background: var(--shell);
    }
    .brand { display: flex; flex-direction: column; gap: 3px; }
    h1 {
      margin: 0;
      font-size: 23px;
      font-weight: 650;
      letter-spacing: 0;
    }
    .subtitle {
      color: var(--muted);
      font-size: 13px;
      line-height: 1.3;
    }
    main {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 430px;
      min-height: calc(100vh - 64px);
    }
    .video-pane {
      padding: 18px 18px 20px;
      display: flex;
      flex-direction: column;
      gap: 14px;
      min-width: 0;
    }
    .video-frame {
      width: 100%;
      aspect-ratio: 4 / 3;
      background: #080a0c;
      border: 1px solid var(--line);
      border-radius: 6px;
      overflow: hidden;
      position: relative;
    }
    .video-frame img {
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
    }
    .video-label {
      position: absolute;
      left: 12px;
      top: 12px;
      display: flex;
      gap: 8px;
      align-items: center;
      padding: 7px 9px;
      border: 1px solid rgba(255,255,255,0.12);
      border-radius: 5px;
      background: rgba(8, 10, 12, 0.78);
      color: var(--soft);
      font-size: 12px;
      font-weight: 650;
    }
    .dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--ok);
      display: inline-block;
    }
    .side {
      border-left: 1px solid var(--line);
      background: var(--panel);
      padding: 18px;
      overflow-y: auto;
      max-height: calc(100vh - 64px);
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
    }
    .metric, .section, .report-panel {
      background: var(--panel-2);
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 12px;
    }
    .metric {
      min-height: 88px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
    }
    .metric label, .section h2 {
      display: block;
      margin: 0 0 8px;
      color: var(--muted);
      font-size: 12px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0;
    }
    .metric strong {
      font-size: 24px;
      font-weight: 700;
      overflow-wrap: anywhere;
    }
    .metric small {
      color: var(--muted);
      font-size: 12px;
      line-height: 1.3;
    }
    .status {
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 10px 14px;
      font-weight: 700;
      min-width: 132px;
      text-align: center;
      background: var(--panel-2);
    }
    .normal { color: var(--ok); }
    .warning { color: var(--warn); }
    .emergency { color: var(--danger); }
    .monitoring, .starting { color: var(--blue); }
    .stack { display: grid; gap: 12px; }
    .section-title {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 12px;
      margin-bottom: 4px;
    }
    .section-title h2 { margin: 0; }
    .section-title span {
      color: var(--muted);
      font-size: 12px;
      white-space: nowrap;
    }
    .row {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      color: var(--muted);
      font-size: 14px;
      border-bottom: 1px solid var(--line);
      padding: 8px 0;
    }
    .row:last-child { border-bottom: 0; padding-bottom: 0; }
    .row b { color: var(--text); font-weight: 650; text-align: right; }
    .current {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
      margin-top: 10px;
    }
    .readout {
      background: var(--panel-3);
      border: 1px solid var(--line);
      border-radius: 5px;
      padding: 10px;
      min-height: 68px;
    }
    .readout span {
      display: block;
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      font-weight: 650;
      margin-bottom: 6px;
    }
    .readout b {
      display: block;
      color: var(--text);
      font-size: 18px;
      overflow-wrap: anywhere;
    }
    .severity-strip {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 8px;
      margin-top: 8px;
    }
    .severity-box {
      background: var(--panel-3);
      border: 1px solid var(--line);
      border-radius: 5px;
      padding: 10px;
    }
    .severity-box span {
      display: block;
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 7px;
      font-weight: 650;
    }
    .severity-box b { font-size: 20px; }
    .event {
      border-bottom: 1px solid var(--line);
      padding: 10px;
      font-size: 13px;
      color: var(--muted);
      background: var(--panel-3);
      border: 1px solid var(--line);
      border-radius: 5px;
      margin-top: 8px;
    }
    .event strong {
      display: flex;
      justify-content: space-between;
      gap: 10px;
      color: var(--text);
      font-size: 14px;
      margin-bottom: 5px;
    }
    .event .event-meta { line-height: 1.45; }
    .pill {
      display: inline-block;
      border-radius: 999px;
      border: 1px solid var(--line);
      padding: 2px 7px;
      font-size: 11px;
      color: var(--soft);
      background: #151a1d;
    }
    .report-actions {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 10px;
    }
    .report {
      white-space: pre-wrap;
      max-height: 460px;
      overflow: auto;
      color: #dce5e8;
      line-height: 1.55;
      font-size: 13px;
      background: var(--panel-3);
      border: 1px solid var(--line);
      border-radius: 5px;
      padding: 12px;
      margin: 0;
    }
    .chart-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 12px;
    }
    .chart-tile {
      background: var(--panel-3);
      border: 1px solid var(--line);
      border-radius: 5px;
      padding: 8px;
      min-height: 180px;
    }
    .chart-tile img {
      width: 100%;
      display: block;
      border-radius: 3px;
      background: #f8fafb;
    }
    .chart-tile span {
      display: block;
      color: var(--muted);
      font-size: 12px;
      font-weight: 650;
      margin-bottom: 6px;
      text-transform: uppercase;
    }
    a {
      color: var(--blue);
      text-decoration: none;
      font-weight: 650;
    }
    .empty {
      color: var(--muted);
      font-size: 13px;
      padding: 10px 0;
    }
    @media (max-width: 980px) {
      main { grid-template-columns: 1fr; }
      .side { max-height: none; border-left: 0; border-top: 1px solid var(--line); }
      .grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      header { padding: 0 14px; }
      h1 { font-size: 19px; }
      .current { grid-template-columns: 1fr; }
      .chart-grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>DeepGas Control Dashboard</h1>
      <div class="subtitle">Thermal leak monitoring, geofence risk tracking and incident reporting</div>
    </div>
    <div id="status" class="status starting">Starting</div>
  </header>
  <main>
    <section class="video-pane">
      <div class="video-frame">
        <div class="video-label"><span class="dot"></span><span>Processed thermal stream</span></div>
        <img src="/stream" alt="DeepGas thermal stream">
      </div>
      <div class="grid">
        <div class="metric"><label>Frames</label><strong id="frames">0</strong><small>processed in this run</small></div>
        <div class="metric"><label>Alerts</label><strong id="alerts">0</strong><small>confirmed detections</small></div>
        <div class="metric"><label>Maximum</label><strong id="maxSeverity">none</strong><small>highest severity reached</small></div>
        <div class="metric"><label>Run</label><strong id="passNumber">0</strong><small>simulation pass</small></div>
      </div>
      <section class="report-panel">
        <div class="report-actions">
          <div>
            <div class="section-title"><h2>English Incident Report</h2></div>
            <div class="subtitle">Updated when a simulation pass finishes</div>
          </div>
          <a href="/api/report" target="_blank">Open report</a>
        </div>
        <div class="chart-grid">
          <div class="chart-tile"><span>Detected cloud area</span><img src="/charts/area_over_time.png" alt="Detected cloud area chart"></div>
          <div class="chart-tile"><span>Severity timeline</span><img src="/charts/severity_timeline.png" alt="Severity timeline chart"></div>
          <div class="chart-tile"><span>Optical flow</span><img src="/charts/optical_flow.png" alt="Optical flow chart"></div>
          <div class="chart-tile"><span>Risk zone contact</span><img src="/charts/risk_zone_timeline.png" alt="Risk zone contact chart"></div>
        </div>
        <pre id="report" class="report">Report is not available yet.</pre>
      </section>
    </section>
    <aside class="side stack">
      <section class="section">
        <div class="section-title">
          <h2>Current Detection</h2>
          <span id="reportPath">-</span>
        </div>
        <div class="current">
          <div class="readout"><span>Severity</span><b id="severity">none</b></div>
          <div class="readout"><span>Area</span><b id="area">0 px</b></div>
          <div class="readout"><span>Centroid</span><b id="centroid">-</b></div>
          <div class="readout"><span>Optical Flow</span><b id="flow">0.00</b></div>
        </div>
        <div class="row"><span>Risk zones</span><b id="zones">none</b></div>
      </section>
      <section class="section">
        <div class="section-title">
          <h2>Severity Breakdown</h2>
          <span>live counts</span>
        </div>
        <div class="severity-strip">
          <div class="severity-box"><span>Notice</span><b id="noticeCount">0</b></div>
          <div class="severity-box"><span>Warning</span><b id="warningCount">0</b></div>
          <div class="severity-box"><span>Emergency</span><b id="emergencyCount">0</b></div>
        </div>
      </section>
      <section class="section">
        <div class="section-title">
          <h2>Latest Events</h2>
          <span>newest first</span>
        </div>
        <div id="events"></div>
      </section>
    </aside>
  </main>
  <script>
    const statusEl = document.getElementById("status");

    function fmt(value, fallback = "-") {
      return value === undefined || value === null || value === "" ? fallback : value;
    }

    function setStatus(status) {
      const normalized = String(status || "Starting").toLowerCase();
      statusEl.textContent = status;
      statusEl.className = "status " + normalized;
    }

    async function refresh() {
      const response = await fetch("/api/state");
      const state = await response.json();
      setStatus(state.status);
      document.getElementById("frames").textContent = state.frames;
      document.getElementById("alerts").textContent = state.alerts;
      document.getElementById("maxSeverity").textContent = state.max_severity;
      document.getElementById("passNumber").textContent = state.pass_number;
      document.getElementById("reportPath").textContent = fmt(state.last_report_path);

      const alert = state.current_alert;
      document.getElementById("severity").textContent = alert ? alert.severity : "none";
      document.getElementById("area").textContent = alert ? `${alert.area_px.toFixed(1)} px` : "0 px";
      document.getElementById("centroid").textContent = alert ? `(${alert.centroid[0]}, ${alert.centroid[1]})` : "-";
      document.getElementById("flow").textContent = alert ? alert.flow_magnitude.toFixed(2) : "0.00";
      document.getElementById("zones").textContent = alert && alert.zones.length ? alert.zones.join(", ") : "none";

      const counts = state.severity_counts || {};
      document.getElementById("noticeCount").textContent = counts.notice || 0;
      document.getElementById("warningCount").textContent = counts.warning || 0;
      document.getElementById("emergencyCount").textContent = counts.emergency || 0;

      const events = document.getElementById("events");
      events.innerHTML = "";
      const recentEvents = (state.events || []).slice(0, 12);
      if (!recentEvents.length) {
        const empty = document.createElement("div");
        empty.className = "empty";
        empty.textContent = "No leak event has been detected in this pass yet.";
        events.appendChild(empty);
      }
      recentEvents.forEach((event) => {
        const item = document.createElement("div");
        item.className = "event";
        const zones = event.zones && event.zones.length ? event.zones.join(", ") : "none";
        item.innerHTML = `<strong><span>${event.severity.toUpperCase()} · ${event.area_px.toFixed(0)} px</span><span class="pill">${zones}</span></strong>
          <div class="event-meta">centroid (${event.centroid[0]}, ${event.centroid[1]}) · flow ${event.flow_magnitude.toFixed(2)}</div>`;
        events.appendChild(item);
      });

      const reportResponse = await fetch("/api/report");
      document.getElementById("report").textContent = await reportResponse.text();
    }

    refresh();
    setInterval(refresh, 1000);
  </script>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the DeepGas local dashboard.")
    parser.add_argument("--config", default="config/default.yaml", help="Path to YAML configuration.")
    parser.add_argument("--source", default=None, help="Camera index or video path.")
    parser.add_argument("--host", default="127.0.0.1", help="Dashboard host.")
    parser.add_argument("--port", type=int, default=8000, help="Dashboard port.")
    parser.add_argument("--fast", action="store_true", help="Process video as fast as possible.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    config = load_config(args.config)
    config.ui.preview = False
    if args.source is not None:
        config.input.source = int(args.source) if args.source.isdigit() else args.source

    state = DashboardState()
    processor = DashboardProcessor(config, state, realtime=not args.fast)
    processor.start()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    LOGGER.info("DeepGas dashboard running at http://%s:%s", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Dashboard stopped")
    finally:
        state.running = False
        server.server_close()


if __name__ == "__main__":
    main()
