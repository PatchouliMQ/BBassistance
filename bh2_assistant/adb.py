from __future__ import annotations

import concurrent.futures
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time

import cv2
import numpy as np


MUMU_DEFAULT_PORTS = (
    16384, 16386, 16388, 16390,  # MuMu 12 / Android 15 multi-instance
    7555, 7557, 7559, 7561,      # MuMu classic
    21503, 22471, 27183,         # MuMu X and older variants
)


class AdbError(RuntimeError):
    pass


class AdbCancelled(AdbError):
    pass


def _find_mumu_adb() -> str | None:
    try:
        import winreg
    except ImportError:
        return None

    uninstall_key = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\MuMuPlayer"
    for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
            try:
                with winreg.OpenKey(hive, uninstall_key, 0, winreg.KEY_READ | view) as key:
                    location, _ = winreg.QueryValueEx(key, "InstallLocation")
            except OSError:
                continue
            if not isinstance(location, str) or not location.strip():
                continue
            adb = Path(os.path.expandvars(location.strip().strip('"'))) / "nx_main" / "adb.exe"
            if adb.is_file():
                return str(adb)
    return None


def find_adb() -> str | None:
    configured = os.environ.get("ADB_PATH")
    candidates = [
        configured,
        shutil.which("adb"),
        str(Path(os.environ.get("LOCALAPPDATA", "")) / "Android" / "Sdk" / "platform-tools" / "adb.exe"),
        str(Path.home() / "AppData" / "Local" / "Android" / "Sdk" / "platform-tools" / "adb.exe"),
    ]
    installed = next((item for item in candidates if item and Path(item).is_file()), None)
    return installed or _find_mumu_adb()


def parse_devices(output: str) -> list[str]:
    devices: list[str] = []
    for line in output.splitlines()[1:]:
        fields = line.strip().split()
        if len(fields) >= 2 and fields[1] == "device":
            devices.append(fields[0])
    return devices


def activity_package(activity: str) -> str:
    """Extract the package from Android's foreground activity component."""
    component = re.search(r"(?:^|[\s{])([\w.]+)/[^\s}]+", activity)
    return component.group(1) if component else ""


def is_successful_adb_connect(output: str) -> bool:
    """Return True only for ADB's two successful connect responses."""

    normalized = " ".join(output.lower().split())
    return "connected to " in normalized or "already connected to " in normalized


def scan_mumu_endpoints(
    executable: str,
    host: str = "127.0.0.1",
    ports: tuple[int, ...] | list[int] | None = None,
    *,
    timeout_per_port: float = 2.5,
    max_workers: int = 4,
) -> list[str]:
    """Probe a bounded set of known MuMu ADB ports without blocking serial discovery."""

    candidates = tuple(ports or MUMU_DEFAULT_PORTS)

    def probe(port: int) -> str | None:
        endpoint = f"{host}:{port}"
        try:
            result = subprocess.run(
                [executable, "connect", endpoint],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_per_port,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        return endpoint if is_successful_adb_connect(result.stdout or "") else None

    live: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for endpoint in pool.map(probe, candidates):
            if endpoint is not None:
                live.append(endpoint)
    return sorted(live, key=lambda value: int(value.rsplit(":", 1)[1]))


class AdbClient:
    def __init__(self, executable: str | None = None):
        self.executable = executable or find_adb()
        self.cancel_event: threading.Event | None = None

    def set_cancel_event(self, event: threading.Event | None) -> None:
        self.cancel_event = event

    def _check_cancelled(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise AdbCancelled("用户已手动停止任务")

    def raise_if_cancelled(self) -> None:
        self._check_cancelled()

    @property
    def available(self) -> bool:
        return bool(self.executable)

    def devices(self) -> list[str]:
        result = self._run(["devices"], text=True)
        return parse_devices(result.stdout)

    def discover_mumu(self) -> tuple[list[str], list[str]]:
        """Return reachable TCP endpoints and all already-online ADB serials.

        New MuMu releases may expose a device as ``emulator-XXXX`` instead of
        a connectable localhost port, so the ordinary device list is an
        independent discovery source rather than a consequence of port scan.
        """

        if not self.executable:
            return [], []
        try:
            devices = self.devices()
        except AdbError:
            devices = []
        endpoints = scan_mumu_endpoints(self.executable)
        try:
            refreshed_devices = self.devices()
        except AdbError:
            refreshed_devices = []
        merged_devices = list(dict.fromkeys([*devices, *refreshed_devices]))
        return endpoints, merged_devices

    def connect(self, endpoint: str) -> str:
        result = self._run(["connect", endpoint], text=True)
        output = result.stdout.strip()
        if "connected" not in output.lower():
            raise AdbError(output or f"无法连接 {endpoint}")
        return output

    def disconnect(self, endpoint: str) -> str:
        result = self._run(["disconnect", endpoint], text=True)
        return result.stdout.strip()

    def ensure_connected(
        self,
        endpoint: str,
        attempts: int = 5,
        delay_seconds: float = 2.0,
    ) -> None:
        """Wait for a TCP ADB target to return to the online state.

        MuMu briefly reports ``offline`` after closing and reopening an app tab.
        A bounded reconnect loop makes recovery deterministic without restarting
        the whole emulator or looping forever.
        """

        last_error = "device offline"
        for attempt in range(1, attempts + 1):
            try:
                if endpoint in self.devices():
                    return
                # ``adb connect`` can say "already connected" while the TCP
                # transport is still listed as offline.  Drop that stale
                # transport before establishing a fresh one.
                try:
                    self.disconnect(endpoint)
                except AdbError:
                    pass
                self.connect(endpoint)
                if endpoint in self.devices():
                    return
                last_error = f"{endpoint} is not online"
            except AdbError as exc:
                last_error = str(exc)
            if attempt < attempts:
                time.sleep(delay_seconds)
        raise AdbError(f"ADB reconnect failed after {attempts} attempts: {last_error}")

    def screenshot(self, serial: str) -> np.ndarray:
        try:
            result = self._run(["-s", serial, "exec-out", "screencap", "-p"])
        except AdbError as exc:
            message = str(exc).lower()
            if not any(marker in message for marker in ("closed", "offline")) or ":" not in serial:
                raise
            # MuMu occasionally keeps an offline TCP transport listed after
            # closing it behind ADB.  Rebuild the transport, then retry once.
            self.ensure_connected(serial, attempts=3, delay_seconds=0.8)
            result = self._run(["-s", serial, "exec-out", "screencap", "-p"])
        frame = cv2.imdecode(np.frombuffer(result.stdout, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise AdbError("设备返回的截图无法解码")
        return frame

    def tap(self, serial: str, x: int, y: int) -> None:
        self._check_cancelled()
        self._run(["-s", serial, "shell", "input", "tap", str(x), str(y)])

    def input_alphanumeric(self, serial: str, value: str) -> None:
        if not (value and value.isascii() and value.isalnum()):
            raise ValueError("仅支持输入英文字母和数字")
        self._check_cancelled()
        self._run(["-s", serial, "shell", "input", "text", value])

    def keyevent(self, serial: str, code: int, longpress: bool = False) -> None:
        self._check_cancelled()
        args = ["-s", serial, "shell", "input", "keyevent"]
        if longpress:
            args.append("--longpress")
        self._run([*args, str(code)])

    def raw_key_event(
        self,
        serial: str,
        code: int,
        pressed: bool,
        device: str = "/dev/input/event4",
    ) -> None:
        """Inject an explicit Linux key-down or key-up event.

        Android's ``input keyevent --longpress`` always emits a matching key-up,
        so it cannot represent overlapping D+K or D+S input.  MuMu exposes its
        virtual keyboard as ``Xiaomi Input``; writing EV_KEY followed by
        SYN_REPORT keeps the key held until the corresponding release arrives.
        """

        if not device.startswith("/dev/input/event"):
            raise ValueError(f"Unsupported input device: {device}")
        if pressed:
            self._check_cancelled()
        value = "1" if pressed else "0"
        self._run(["-s", serial, "shell", "sendevent", device, "1", str(code), value])
        self._run(["-s", serial, "shell", "sendevent", device, "0", "0", "0"])

    def motion_event(self, serial: str, action: str, x: int, y: int) -> None:
        """Inject one persistent touchscreen motion event.

        Separate DOWN/MOVE/UP calls let the combat controller keep the virtual
        joystick held while keyboard attack events are sent between MOVE calls.
        """

        normalized = action.upper()
        if normalized not in {"DOWN", "MOVE", "UP", "CANCEL"}:
            raise ValueError(f"不支持的触摸动作：{action}")
        if normalized not in {"UP", "CANCEL"}:
            self._check_cancelled()
        self._run(
            [
                "-s", serial, "shell", "input", "motionevent",
                normalized, str(x), str(y),
            ]
        )

    def start_package(self, serial: str, package: str) -> None:
        self._check_cancelled()
        component = self._run(
            ["-s", serial, "shell", "cmd", "package", "resolve-activity", "--brief", package],
            text=True,
        ).stdout.strip().splitlines()
        if not component or "/" not in component[-1]:
            raise AdbError(f"无法解析应用启动入口：{package}")
        self._run(["-s", serial, "shell", "am", "start", "-n", component[-1]], text=True)

    def force_stop_package(self, serial: str, package: str) -> None:
        self._check_cancelled()
        if not package or any(character.isspace() for character in package):
            raise ValueError(f"Invalid Android package: {package!r}")
        self._run(["-s", serial, "shell", "am", "force-stop", package], text=True)

    def restart_package(self, serial: str, package: str) -> None:
        """Close and relaunch one Android package through the device runtime."""

        if ":" in serial:
            self.ensure_connected(serial)
        try:
            self.force_stop_package(serial, package)
        except AdbError as exc:
            if ":" not in serial or not any(marker in str(exc).lower() for marker in ("closed", "offline")):
                raise
            self.ensure_connected(serial, attempts=3, delay_seconds=0.8)
            self.force_stop_package(serial, package)
        time.sleep(1.0)
        try:
            self.start_package(serial, package)
        except AdbError as exc:
            if ":" not in serial or not any(marker in str(exc).lower() for marker in ("closed", "offline")):
                raise
            self.ensure_connected(serial, attempts=3, delay_seconds=0.8)
            self.start_package(serial, package)

    def current_activity(self, serial: str) -> str:
        result = self._run(
            ["-s", serial, "shell", "dumpsys", "activity", "activities"],
            text=True,
        )
        for line in result.stdout.splitlines():
            if "topResumedActivity=" in line:
                return line.split("topResumedActivity=", 1)[1].strip()
        return ""

    def ui_hierarchy(self, serial: str) -> str:
        """Return Android's current accessibility/UI hierarchy as XML."""

        direct = self._run(
            ["-s", serial, "shell", "uiautomator", "dump", "/dev/tty"],
            text=True,
        ).stdout
        if "<?xml" in direct:
            return direct[direct.index("<?xml") :]

        remote = "/sdcard/bh2-window-dump.xml"
        self._run(["-s", serial, "shell", "uiautomator", "dump", remote], text=True)
        result = self._run(["-s", serial, "exec-out", "cat", remote])
        return result.stdout.decode("utf-8", "replace")

    def swipe(self, serial: str, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 500) -> None:
        self._check_cancelled()
        self._run(
            [
                "-s", serial, "shell", "input", "touchscreen", "swipe",
                str(x1), str(y1), str(x2), str(y2), str(duration_ms),
            ]
        )

    def _run(self, args: list[str], text: bool = False) -> subprocess.CompletedProcess:
        if not self.executable:
            raise AdbError("未找到 ADB。请安装 Android platform-tools，或设置 ADB_PATH。")
        try:
            return subprocess.run(
                [self.executable, *args],
                check=True,
                capture_output=True,
                text=text,
                timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired as exc:
            raise AdbError("ADB 操作超时") from exc
        except subprocess.CalledProcessError as exc:
            details = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8", "replace")
            raise AdbError(details.strip() or "ADB 操作失败") from exc
