"""Cached, server-only quota checks; never make inference calls to probe availability."""
import os
import time
from threading import Lock

import httpx


class DemoStatus:
    def __init__(self):
        self.lock = Lock()
        self.key = None
        self.expires = 0
        self.cached = None

    def unavailable(self, message):
        with self.lock:
            self.key = os.environ.get("OPENROUTER_API_KEY", "")
            self.cached = {"available": False, "message": message}
            self.expires = time.monotonic() + 60

    def check(self):
        key = os.environ.get("OPENROUTER_API_KEY", "")
        if not key:
            return {"available": False, "message": "La demo no está disponible: falta configurar el acceso."}
        with self.lock:
            if key == self.key and time.monotonic() < self.expires:
                return dict(self.cached)
            try:
                response = httpx.get("https://openrouter.ai/api/v1/key",
                                     headers={"Authorization": f"Bearer {key}"}, timeout=5)
                response.raise_for_status()
                data = response.json()["data"]
                quota = data.get("free_model_daily_requests", {})
                model = os.environ.get("OPENROUTER_DEMO_MODEL", "openrouter/free")
                if (model == "openrouter/free" or model.endswith(":free")) and quota.get("remaining") == 0:
                    result = {"available": False, "message": "La demo ha agotado su cuota gratuita de hoy. Se renueva a medianoche UTC."}
                elif data.get("limit_remaining") is not None and data["limit_remaining"] <= 0:
                    result = {"available": False, "message": "La demo ha alcanzado el límite de crédito de su clave."}
                else:
                    result = {"available": True, "message": "Demo disponible. El servicio gratuito puede tener interrupciones."}
            except Exception:
                # No raw exceptions: HTTP client errors may contain authorization headers.
                result = {"available": None, "message": "No se ha podido comprobar la disponibilidad de la demo. Puedes intentarlo."}
            self.key, self.cached, self.expires = key, result, time.monotonic() + 60
            return dict(result)


demo_status = DemoStatus()
