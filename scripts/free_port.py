
"""Kill whatever listens on a TCP port, so the panel can always start.

run_panel.bat calls this before starting the server: a crashed or forgotten panel
leaves the socket bound and the next start dies with WinError 10048. Killing the
holder is safe here because the only thing we ever bind on that port is our own
panel.

    python scripts/free_port.py 8765
"""

from __future__ import annotations

import subprocess
import sys
import time


def listeners(port: int) -> list:
    """PIDs listening on the port, from psutil when available, netstat otherwise."""
    try:
        import psutil
    except ImportError:
        psutil = None
    if psutil is not None:
        pids = set()
        for connection in psutil.net_connections(kind="inet"):
            address = connection.laddr
            if address and address.port == port and connection.status == "LISTEN":
                if connection.pid:
                    pids.add(int(connection.pid))
        return sorted(pids)
    pids = set()
    try:
        text = subprocess.run(["netstat", "-ano"], capture_output=True, text=True,
                              timeout=10).stdout
    except Exception:
        return []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[3].upper() == "LISTENING" and parts[1].endswith(":%d" % port):
            try:
                pids.add(int(parts[4]))
            except ValueError:
                continue
    return sorted(pids)


def kill(pid: int) -> bool:
    try:
        import psutil

        process = psutil.Process(pid)
        name = process.name()
        command = " ".join(process.cmdline())[:120]
        process.kill()
        process.wait(timeout=5)
        print("  killed pid %d (%s) %s" % (pid, name, command))
        return True
    except ImportError:
        done = subprocess.run(["taskkill", "/f", "/pid", str(pid)], capture_output=True, text=True)
        print("  taskkill pid %d -> %d" % (pid, done.returncode))
        return done.returncode == 0
    except Exception as exc:
        print("  could not kill pid %d: %s" % (pid, exc))
        return False


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: free_port.py <port>")
        return 2
    port = int(sys.argv[1])
    pids = listeners(port)
    if not pids:
        print("port %d is free" % port)
        return 0
    print("port %d held by %s" % (port, ", ".join(str(pid) for pid in pids)))
    for pid in pids:
        kill(pid)
    for _ in range(20):
        if not listeners(port):
            print("port %d released" % port)
            return 0
        time.sleep(0.25)
    print("port %d is still held after 5 s" % port)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
