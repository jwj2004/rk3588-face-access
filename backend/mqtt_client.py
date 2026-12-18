"""MQTT 下发开门指令；无 broker 时降级为本地日志模拟。"""

from __future__ import annotations

import json
import time
from typing import Any

from configs.config import LOG_DIR, MQTT


class DoorMQTT:
    def __init__(self):
        self.enabled = MQTT["enabled"]
        self._client = None
        self.last_payload: dict[str, Any] | None = None
        if self.enabled:
            try:
                import paho.mqtt.client as mqtt

                self._client = mqtt.Client(client_id=MQTT["client_id"])
                self._client.connect(MQTT["host"], MQTT["port"], keepalive=30)
                self._client.loop_start()
            except Exception as e:
                print(f"[mqtt] connect failed, fallback mock: {e}")
                self.enabled = False
                self._client = None

    def open_door(self, user_id: int | str, name: str, source: str = "face") -> dict[str, Any]:
        payload = {
            "action": "open",
            "user_id": user_id,
            "name": name,
            "source": source,
            "ts": int(time.time()),
        }
        self.last_payload = payload
        if self.enabled and self._client is not None:
            self._client.publish(MQTT["topic_door"], json.dumps(payload, ensure_ascii=False), qos=1)
            mode = "mqtt"
        else:
            path = LOG_DIR / "door_commands.jsonl"
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            mode = "mock_log"
        return {"ok": True, "mode": mode, "payload": payload}


_door: DoorMQTT | None = None


def get_door() -> DoorMQTT:
    global _door
    if _door is None:
        _door = DoorMQTT()
    return _door
