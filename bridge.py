"""
bridge.py - reads the Arduino on the serial port and serves the latest reading
over a local HTTP endpoint, so the Streamlit app never touches the COM port.

Run:   python bridge.py COM5
Check: open http://127.0.0.1:8765/reading in a browser

Endpoints:
  /reading  -> latest reading as JSON
  /pause    -> release the COM port (so the Arduino IDE can upload a sketch)
  /resume   -> take the COM port again
"""
import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import serial  # pip install pyserial

SERIAL_PORT = sys.argv[1] if len(sys.argv) > 1 else "COM5"
BAUD = 9600
HTTP_PORT = 8765

state = {"temp": None, "raw": None, "pct": None, "updated": None,
         "error": None, "paused": False}


def parse_line(line):
    """'Temp: 22.87  |  Raw moisture: 459' -> (temp, raw, None)
       '22.87,43.2'                        -> (temp, None, pct)"""
    m = re.search(r"Temp:\s*(-?\d+(?:\.\d+)?).*?Moisture[^:]*:\s*(\d+)", line, re.IGNORECASE)
    if m:
        t = float(m.group(1))
        if t <= -100:  # DS18B20 error value (-127)
            return None
        return t, int(m.group(2)), None
    try:
        t, pct = (float(x) for x in line.split(","))
        return t, None, pct
    except ValueError:
        return None


def reader():
    while True:
        if state["paused"]:
            time.sleep(0.5)
            continue
        try:
            with serial.Serial(SERIAL_PORT, BAUD, timeout=1) as ser:
                state["error"] = None
                print(f"Connected to {SERIAL_PORT}")
                while not state["paused"]:
                    line = ser.readline().decode(errors="ignore").strip()
                    parsed = parse_line(line)
                    if parsed is None:
                        continue
                    t, raw, pct = parsed
                    state.update(temp=t, raw=raw, pct=pct, updated=time.time())
            print("Port released")
        except Exception as e:  # busy, unplugged, wrong name...
            state["error"] = str(e)
            time.sleep(2)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/pause"):
            state["paused"] = True
        elif self.path.startswith("/resume"):
            state["paused"] = False
        elif not self.path.startswith("/reading"):
            self.send_response(404)
            self.end_headers()
            return
        age = None if state["updated"] is None else time.time() - state["updated"]
        body = json.dumps({**state, "age": age}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # keep the terminal quiet
        pass


if __name__ == "__main__":
    threading.Thread(target=reader, daemon=True).start()
    print(f"Bridge running: http://127.0.0.1:{HTTP_PORT}/reading  (serial port {SERIAL_PORT})")
    print("Press Ctrl+C to stop.")
    ThreadingHTTPServer(("127.0.0.1", HTTP_PORT), Handler).serve_forever()
