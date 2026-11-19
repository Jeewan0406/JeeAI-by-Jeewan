import base64
import socket
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from animal_guard.stream import MjpegServer


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_mjpeg_stream_with_auth():
    port = free_port()
    srv = MjpegServer({"host": "127.0.0.1", "port": port, "user": "u", "password": "p", "fps": 100, "width": 64})
    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3)
        assert e.value.code == 401
        auth = {"Authorization": "Basic " + base64.b64encode(b"u:p").decode()}
        page = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/", headers=auth), timeout=3)
        assert b"stream.mjpg" in page.read()

        def pusher():
            for _ in range(50):
                srv.push(np.zeros((120, 160, 3), np.uint8))
                threading.Event().wait(0.02)

        threading.Thread(target=pusher, daemon=True).start()
        r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/stream.mjpg", headers=auth),
                                   timeout=3)
        chunk = r.read(200)
        assert b"--frame" in chunk and b"image/jpeg" in chunk
    finally:
        srv.close()
