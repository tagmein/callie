"""GLib-friendly Unix Domain Socket client for Callie GTK4 UI."""

from __future__ import annotations

import json
import socket
import threading
import time
from typing import Any, Callable

from gi.repository import GLib

from ..config import default_socket_path


class CallieIPCClient:
    """Thread-safe socket RPC and event-subscription client for GTK4."""

    def __init__(self) -> None:
        self.socket_path = str(default_socket_path())
        self._listeners: list[Callable[[dict[str, Any]], None]] = []
        self._lock = threading.Lock()
        self._stop = False
        self._sub_sock: socket.socket | None = None
        self._sub_thread: threading.Thread | None = None

    def add_listener(self, callback: Callable[[dict[str, Any]], None]) -> None:
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def remove_listener(self, callback: Callable[[dict[str, Any]], None]) -> None:
        with self._lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    def start_subscription(self) -> None:
        if self._sub_thread is not None and self._sub_thread.is_alive():
            return
        self._stop = False
        self._sub_thread = threading.Thread(
            target=self._subscribe_loop,
            daemon=True,
            name="callie-ui-ipc-sub",
        )
        self._sub_thread.start()

    def stop(self) -> None:
        self._stop = True
        if self._sub_sock is not None:
            try:
                self._sub_sock.close()
            except Exception:
                pass
            self._sub_sock = None

    def _dispatch(self, msg: dict[str, Any]) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for cb in listeners:
            try:
                cb(msg)
            except Exception:
                pass

    def _subscribe_loop(self) -> None:
        while not self._stop:
            sock: socket.socket | None = None
            try:
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.connect(self.socket_path)
                self._sub_sock = sock
                sock.sendall((json.dumps({"cmd": "SUBSCRIBE"}) + "\n").encode("utf-8"))
                with sock.makefile("r", encoding="utf-8") as reader:
                    for line in reader:
                        if self._stop:
                            break
                        raw = line.strip()
                        if not raw:
                            continue
                        try:
                            msg = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        GLib.idle_add(self._dispatch, msg)
            except Exception:
                GLib.idle_add(self._dispatch, {"event": "offline", "data": {}})
            finally:
                if sock is not None:
                    try:
                        sock.close()
                    except Exception:
                        pass
                self._sub_sock = None
            if not self._stop:
                time.sleep(1.5)

    def call_sync(self, payload: dict[str, Any], timeout: float = 15.0) -> dict[str, Any]:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        try:
            sock.connect(self.socket_path)
            sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            with sock.makefile("r", encoding="utf-8") as reader:
                line = reader.readline()
                if not line:
                    return {"ok": False, "error": "Empty reply from callied"}
                return json.loads(line)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            try:
                sock.close()
            except Exception:
                pass

    def call_async(
        self,
        payload: dict[str, Any],
        callback: Callable[[dict[str, Any]], None] | None = None,
        timeout: float = 15.0,
    ) -> None:
        def _worker() -> None:
            res = self.call_sync(payload, timeout=timeout)
            if callback:
                GLib.idle_add(callback, res)

        threading.Thread(target=_worker, daemon=True, name="callie-ui-rpc").start()
