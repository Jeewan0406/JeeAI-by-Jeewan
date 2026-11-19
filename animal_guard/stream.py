"""Minimal MJPEG web preview (http://<pi-address>:8080/) for aiming the camera and checking night vision.

Enable only on a trusted network; set a user/password in the config.
"""

from __future__ import annotations

import base64
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

log = logging.getLogger(__name__)

PAGE = b"""<!doctype html><html><head><meta name=viewport content="width=device-width">
<title>Animal Guard</title><style>body{margin:0;background:#111;color:#ddd;font-family:sans-serif}
img{width:100%;max-width:1280px;display:block;margin:auto}</style></head>
<body><img src="/stream.mjpg"></body></html>"""


class MjpegServer:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._jpeg: bytes | None = None
        self._cond = threading.Condition()
        self._last_push = 0.0
        auth = f"{cfg['user']}:{cfg['password']}" if cfg.get("password") else ""
        self._auth = ("Basic " + base64.b64encode(auth.encode()).decode()) if auth else ""
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # silence default access log
                pass

            def _authorised(self) -> bool:
                if not server._auth or self.headers.get("Authorization") == server._auth:
                    return True
                self.send_response(401)
                self.send_header("WWW-Authenticate", 'Basic realm="animal-guard"')
                self.end_headers()
                return False

            def do_GET(self):
                if not self._authorised():
                    return
                if self.path in ("/", "/index.html"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(PAGE)
                elif self.path.startswith("/stream.mjpg"):
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    try:
                        while True:
                            with server._cond:
                                server._cond.wait(timeout=5)
                                jpg = server._jpeg
                            if jpg is None:
                                continue
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                else:
                    self.send_error(404)

        self.httpd = ThreadingHTTPServer((cfg["host"], int(cfg["port"])), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, name="mjpeg", daemon=True).start()
        log.info("preview stream on http://%s:%s/", cfg["host"], cfg["port"])

    def push(self, frame: np.ndarray) -> None:
        now = time.time()
        if now - self._last_push < 1.0 / max(1, self.cfg["fps"]):
            return
        self._last_push = now
        w = int(self.cfg["width"])
        if frame.shape[1] > w:
            frame = cv2.resize(frame, (w, round(frame.shape[0] * w / frame.shape[1])), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self._cond:
                self._jpeg = buf.tobytes()
                self._cond.notify_all()

    def close(self):
        self.httpd.shutdown()
