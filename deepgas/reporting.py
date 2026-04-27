from __future__ import annotations

import json
import shutil
from collections import Counter
import csv
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from deepgas.alerting import LeakAlert, SEVERITY_ORDER
from deepgas.config import ReportingConfig


class ReportRecorder:
    def __init__(self, config: ReportingConfig, source: int | str) -> None:
        self.config = config
        self.source = source
        self.started_at = datetime.now()
        self.ended_at: datetime | None = None
        self.alerts: list[LeakAlert] = []
        self.run_dir = self._build_run_dir()

    def record(self, alert: LeakAlert) -> None:
        if not self.config.enabled:
            return
        self.alerts.append(alert)

    def close(self) -> None:
        if not self.config.enabled:
            return

        self.ended_at = datetime.now()
        self._write_events()
        self._write_csv()
        self._write_summary()
        chart_paths = self._write_charts()
        self._write_report()
        self._archive_latest_outputs(chart_paths)

    def _write_events(self) -> None:
        path = Path(self.config.events_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            for alert in self.alerts:
                file.write(json.dumps(asdict(alert), separators=(",", ":")) + "\n")

    def _write_csv(self) -> None:
        path = Path(self.config.csv_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "timestamp",
                    "severity",
                    "area_px",
                    "bbox_x",
                    "bbox_y",
                    "bbox_width",
                    "bbox_height",
                    "centroid_x",
                    "centroid_y",
                    "flow_magnitude",
                    "zones",
                ],
            )
            writer.writeheader()
            for alert in self.alerts:
                x, y, width, height = alert.bbox
                centroid_x, centroid_y = alert.centroid
                writer.writerow(
                    {
                        "timestamp": alert.timestamp,
                        "severity": alert.severity,
                        "area_px": f"{alert.area_px:.3f}",
                        "bbox_x": x,
                        "bbox_y": y,
                        "bbox_width": width,
                        "bbox_height": height,
                        "centroid_x": centroid_x,
                        "centroid_y": centroid_y,
                        "flow_magnitude": f"{alert.flow_magnitude:.6f}",
                        "zones": "|".join(alert.zones),
                    }
                )

    def _write_summary(self) -> None:
        path = Path(self.config.summary_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._summary_payload(), indent=2), encoding="utf-8")

    def _write_report(self) -> None:
        path = Path(self.config.report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self._render_markdown(), encoding="utf-8")

    def _write_charts(self) -> list[Path]:
        charts_dir = Path(self.config.charts_dir)
        if charts_dir.exists():
            shutil.rmtree(charts_dir)
        charts_dir.mkdir(parents=True, exist_ok=True)

        if not self.alerts:
            return []

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        elapsed = [alert.timestamp - self.alerts[0].timestamp for alert in self.alerts]
        areas = [alert.area_px for alert in self.alerts]
        severities = [SEVERITY_ORDER[alert.severity] for alert in self.alerts]
        flow = [alert.flow_magnitude for alert in self.alerts]
        zone_hits = [1 if alert.zones else 0 for alert in self.alerts]

        paths = [
            self._plot_line_chart(
                charts_dir / "area_over_time.png",
                elapsed,
                areas,
                "Detected Cloud Area",
                "Area (px)",
                "#1f8a9e",
                plt,
            ),
            self._plot_step_chart(
                charts_dir / "severity_timeline.png",
                elapsed,
                severities,
                "Severity Timeline",
                "Severity",
                plt,
            ),
            self._plot_line_chart(
                charts_dir / "optical_flow.png",
                elapsed,
                flow,
                "Optical Flow Magnitude",
                "Flow magnitude",
                "#b7791f",
                plt,
            ),
            self._plot_step_chart(
                charts_dir / "risk_zone_timeline.png",
                elapsed,
                zone_hits,
                "Risk Zone Contact",
                "Zone contact",
                plt,
                y_ticks=([0, 1], ["No", "Yes"]),
            ),
        ]
        plt.close("all")
        return paths

    def _plot_line_chart(self, path: Path, x_values, y_values, title: str, ylabel: str, color: str, plt) -> Path:
        fig, axis = plt.subplots(figsize=(10, 4), dpi=140)
        axis.plot(x_values, y_values, color=color, linewidth=2)
        self._style_axis(axis, title, ylabel)
        axis.set_xlabel("Elapsed time (s)")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return path

    def _plot_step_chart(self, path: Path, x_values, y_values, title: str, ylabel: str, plt, y_ticks=None) -> Path:
        fig, axis = plt.subplots(figsize=(10, 4), dpi=140)
        axis.step(x_values, y_values, where="post", color="#c2413f", linewidth=2)
        self._style_axis(axis, title, ylabel)
        axis.set_xlabel("Elapsed time (s)")
        if y_ticks:
            axis.set_yticks(y_ticks[0], y_ticks[1])
        else:
            axis.set_yticks([1, 2, 3], ["Notice", "Warning", "Emergency"])
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return path

    def _style_axis(self, axis, title: str, ylabel: str) -> None:
        axis.set_title(title, fontsize=13, fontweight="bold")
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.25)
        axis.set_facecolor("#f8fafb")

    def _archive_latest_outputs(self, chart_paths: list[Path]) -> None:
        if not self.config.archive_runs:
            return

        self.run_dir.mkdir(parents=True, exist_ok=True)
        copies = [
            (self.config.report_path, "report.md"),
            (self.config.events_path, "events.jsonl"),
            (self.config.csv_path, "events.csv"),
            (self.config.summary_path, "summary.json"),
        ]
        for source, name in copies:
            source_path = Path(source)
            if source_path.exists():
                shutil.copy2(source_path, self.run_dir / name)

        if chart_paths:
            run_charts_dir = self.run_dir / "charts"
            if run_charts_dir.exists():
                shutil.rmtree(run_charts_dir)
            run_charts_dir.mkdir(parents=True, exist_ok=True)
            for chart_path in chart_paths:
                shutil.copy2(chart_path, run_charts_dir / chart_path.name)

            archived_report = self.run_dir / "report.md"
            if archived_report.exists():
                archived_report.write_text(
                    archived_report.read_text(encoding="utf-8").replace("latest_charts/", "charts/"),
                    encoding="utf-8",
                )

        self._update_index()

    def _update_index(self) -> None:
        index_path = Path(self.config.runs_dir) / "index.json"
        index_path.parent.mkdir(parents=True, exist_ok=True)
        if index_path.exists():
            try:
                index = json.loads(index_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                index = []
        else:
            index = []

        payload = self._summary_payload()
        payload["run_dir"] = str(self.run_dir)
        payload["report_path"] = str(self.run_dir / "report.md")
        payload["events_path"] = str(self.run_dir / "events.jsonl")
        payload["csv_path"] = str(self.run_dir / "events.csv")
        payload["charts_dir"] = str(self.run_dir / "charts")
        index.insert(0, payload)
        index_path.write_text(json.dumps(index[:100], indent=2), encoding="utf-8")

    def _render_markdown(self) -> str:
        ended_at = self.ended_at or datetime.now()
        duration = (ended_at - self.started_at).total_seconds()
        counts = Counter(alert.severity for alert in self.alerts)
        zone_counts = Counter(zone for alert in self.alerts for zone in alert.zones)
        max_severity = self._max_severity()
        first_alert = self.alerts[0] if self.alerts else None
        last_alert = self.alerts[-1] if self.alerts else None

        lines = [
            f"# {self.config.title}",
            "",
            "## Executive Summary",
            "",
            f"- Source: `{self.source}`",
            f"- Run archive: `{self.run_dir}`",
            f"- Started at: {self.started_at.isoformat(timespec='seconds')}",
            f"- Ended at: {ended_at.isoformat(timespec='seconds')}",
            f"- Runtime: {duration:.1f} seconds",
            f"- Total leak alerts: {len(self.alerts)}",
            f"- Maximum severity: {max_severity}",
            "",
            "## Severity Breakdown",
            "",
            f"- Notice: {counts.get('notice', 0)}",
            f"- Warning: {counts.get('warning', 0)}",
            f"- Emergency: {counts.get('emergency', 0)}",
            "",
            "## Risk Zones",
            "",
        ]

        if zone_counts:
            for zone, count in zone_counts.most_common():
                lines.append(f"- {zone}: {count} alert(s)")
        else:
            lines.append("- No configured risk zone was reached.")

        lines.extend(
            [
                "",
                "## Charts",
                "",
                "![Detected Cloud Area](latest_charts/area_over_time.png)",
                "",
                "![Severity Timeline](latest_charts/severity_timeline.png)",
                "",
                "![Optical Flow Magnitude](latest_charts/optical_flow.png)",
                "",
                "![Risk Zone Contact](latest_charts/risk_zone_timeline.png)",
                "",
                "## Detection Narrative",
                "",
                self._narrative(max_severity, first_alert, last_alert, zone_counts),
                "",
                "## First Alert",
                "",
                self._format_alert(first_alert),
                "",
                "## Last Alert",
                "",
                self._format_alert(last_alert),
                "",
                "## Technical Notes",
                "",
                "- Detection used background subtraction to isolate dynamic thermal changes.",
                "- Optical flow was used to confirm movement in the suspected gas cloud.",
                "- Severity was estimated from the smoothed detected area and risk-zone membership.",
            ]
        )
        return "\n".join(lines) + "\n"

    def _summary_payload(self) -> dict[str, object]:
        ended_at = self.ended_at or datetime.now()
        duration = (ended_at - self.started_at).total_seconds()
        counts = Counter(alert.severity for alert in self.alerts)
        zone_counts = Counter(zone for alert in self.alerts for zone in alert.zones)
        first_alert = self.alerts[0] if self.alerts else None
        last_alert = self.alerts[-1] if self.alerts else None

        return {
            "source": str(self.source),
            "started_at": self.started_at.isoformat(timespec="seconds"),
            "ended_at": ended_at.isoformat(timespec="seconds"),
            "runtime_seconds": round(duration, 3),
            "total_alerts": len(self.alerts),
            "maximum_severity": self._max_severity(),
            "severity_counts": {
                "notice": counts.get("notice", 0),
                "warning": counts.get("warning", 0),
                "emergency": counts.get("emergency", 0),
            },
            "risk_zone_counts": dict(zone_counts),
            "first_alert": asdict(first_alert) if first_alert else None,
            "last_alert": asdict(last_alert) if last_alert else None,
        }

    def _max_severity(self) -> str:
        if not self.alerts:
            return "none"
        return max(self.alerts, key=lambda alert: SEVERITY_ORDER[alert.severity]).severity

    def _build_run_dir(self) -> Path:
        stamp = self.started_at.strftime("%Y-%m-%d_%H-%M-%S")
        return Path(self.config.runs_dir) / stamp

    def _narrative(
        self,
        max_severity: str,
        first_alert: LeakAlert | None,
        last_alert: LeakAlert | None,
        zone_counts: Counter[str],
    ) -> str:
        if first_alert is None or last_alert is None:
            return "No leak-like thermal movement was detected during this run."

        zone_text = " No virtual risk zone was reached."
        if zone_counts:
            zones = ", ".join(zone_counts.keys())
            zone_text = f" The detected cloud reached the following virtual risk zone(s): {zones}."

        return (
            "DeepGas detected a moving thermal anomaly consistent with a gas-cloud event. "
            f"The first alert was classified as {first_alert.severity} near {first_alert.centroid}. "
            f"During the run, the maximum severity reached {max_severity}. "
            f"The last tracked position was near {last_alert.centroid}, with an estimated area of "
            f"{last_alert.area_px:.1f} pixels and optical-flow magnitude of {last_alert.flow_magnitude:.2f}."
            f"{zone_text}"
        )

    def _format_alert(self, alert: LeakAlert | None) -> str:
        if alert is None:
            return "No alert was recorded."

        zones = ", ".join(alert.zones) if alert.zones else "none"
        return "\n".join(
            [
                f"- Severity: {alert.severity}",
                f"- Area: {alert.area_px:.1f} px",
                f"- Centroid: {alert.centroid}",
                f"- Bounding box: {alert.bbox}",
                f"- Optical flow magnitude: {alert.flow_magnitude:.2f}",
                f"- Risk zones: {zones}",
            ]
        )
