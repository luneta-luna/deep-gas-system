from __future__ import annotations

import json
import logging
from dataclasses import asdict

from deepgas.alerting import LeakAlert
from deepgas.config import MqttConfig

LOGGER = logging.getLogger(__name__)


class MqttTelemetry:
    def __init__(self, config: MqttConfig) -> None:
        self.config = config
        self.client = None

    def connect(self) -> None:
        if not self.config.enabled:
            return

        import paho.mqtt.client as mqtt

        self.client = mqtt.Client(client_id=self.config.client_id)
        if self.config.username:
            self.client.username_pw_set(self.config.username, self.config.password)

        self.client.connect(self.config.host, self.config.port)
        self.client.loop_start()
        LOGGER.info("MQTT telemetry connected to %s:%s", self.config.host, self.config.port)

    def publish(self, alert: LeakAlert) -> None:
        if self.client is None:
            return

        payload = json.dumps(asdict(alert), separators=(",", ":"))
        self.client.publish(self.config.topic, payload=payload, qos=1)

    def close(self) -> None:
        if self.client is None:
            return

        self.client.loop_stop()
        self.client.disconnect()

