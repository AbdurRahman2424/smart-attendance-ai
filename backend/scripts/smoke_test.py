"""End-to-end smoke test against a running API.

Usage: python scripts/smoke_test.py [http://localhost:8000]

Works in mock pipeline mode: same image is enrolled and then submitted as a
class photo, so it must match itself. Exits non-zero on any failure.
"""
from __future__ import annotations

import http.client
import io
import json
import sys
import time
import uuid
from urllib.parse import urlparse

import numpy as np
from PIL import Image

url = urlparse((sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"))
HOST, PORT = url.hostname or "localhost", url.port or 80
failures = 0
face_path = None
if "--face" in sys.argv:
    face_path = sys.argv[sys.argv.index("--face") + 1]


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    print(("PASS " if ok else "FAIL ") + name + (f" -> {detail}" if detail else ""))
    if not ok:
        failures += 1


def multipart(fields: dict, files: dict) -> tuple[str, bytes]:
    boundary = uuid.uuid4().hex
    body = b""
    for k, v in fields.items():
        body += f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
    for k, (filename, content) in files.items():
        body += (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"; '
            f'filename="{filename}"\r\nContent-Type: image/jpeg\r\n\r\n'
        ).encode() + content + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    return boundary, body


def call(method: str, path: str, body=None, ctype=None):
    conn = http.client.HTTPConnection(HOST, PORT, timeout=60)
    headers = {"Content-Type": ctype} if ctype else {}
    conn.request(method, path, body=body, headers=headers)
    r = conn.getresponse()
    data = r.read().decode()
    conn.close()
    return r.status, data


def make_image() -> bytes:
    rng = np.random.default_rng(7)
    arr = (rng.random((240, 240, 3)) * 255).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


for _ in range(60):  # wait for server
    try:
        if call("GET", "/api/health")[0] == 200:
            break
    except OSError:
        time.sleep(0.5)

status, body = call("GET", "/api/health")
check("health", status == 200, body)
real_detector = json.loads(body).get("detector") != "mock" if status == 200 else False

status, body = call(
    "POST", "/api/students",
    json.dumps({"name": "Smoke Test", "roll_no": f"SMOKE-{uuid.uuid4().hex[:6]}"}),
    "application/json",
)
check("create student", status == 201, body)
sid = json.loads(body)["id"]

image = open(face_path, "rb").read() if face_path else make_image()

if real_detector and not face_path:
    print("SKIP enroll/session: real detector active, pass --face <path to a face photo>")
else:
    b, payload = multipart({}, {"files": ("face.jpg", image)})
    status, body = call("POST", f"/api/students/{sid}/enroll", payload, f"multipart/form-data; boundary={b}")
    check("enroll", status == 200 and json.loads(body)["templates_stored"] == 1, body)

    b, payload = multipart(
        {"course": "SMOKE", "session_date": "2026-01-01"},
        {"files": ("class1.jpg", image)},
    )
    status, body = call("POST", "/api/attendance/session", payload, f"multipart/form-data; boundary={b}")
    summary = json.loads(body) if status == 200 else {}
    check(
        "session marks student",
        status == 200 and summary.get("marked") == ["Smoke Test"],
        f"marked={summary.get('marked')} absent={summary.get('absent')} flagged={summary.get('flagged')}",
    )

    status, body = call("GET", "/api/attendance?date=2026-01-01&course=SMOKE")
    check("records listed", status == 200 and len(json.loads(body)) == 1, body)

status, body = call("GET", "/api/attendance/export.csv?date=2026-01-01&course=SMOKE")
check("csv export", status == 200 and "roll_no" in body.splitlines()[0])

status, body = call("DELETE", f"/api/students/{sid}")
check("right to erasure", status == 200, body)

print("\n" + ("ALL CHECKS PASSED" if failures == 0 else f"{failures} CHECK(S) FAILED"))
sys.exit(1 if failures else 0)
