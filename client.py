# -*- coding: utf-8 -*-
"""Nakawari Poser — 常駐 Python 3.12 ワーカーとの非同期 JSON-line 通信クライアント。"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import setup_manager

_NO_WINDOW = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


class AIMotionClient:
    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen] = None
        self._q: Optional[queue.Queue] = None
        self._lock = threading.Lock()
        self._ready = False
        self._busy = False
        self._cancel_requested = False
        self._status = "Stopped"
        self._ai_root = ""

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and self._ready

    @property
    def is_busy(self) -> bool:
        return self._busy

    @property
    def status(self) -> str:
        return self._status

    def _worker_script(self) -> str:
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker_server.py")

    def _send(self, obj: Dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.poll() is not None or proc.stdin is None:
            raise RuntimeError("AI worker is not running.")
        proc.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
        proc.stdin.flush()

    def _recv(self, timeout: float = 0.2) -> Optional[Dict[str, Any]]:
        q = self._q
        if q is None:
            return None
        try:
            raw = q.get(timeout=timeout)
        except queue.Empty:
            return None
        try:
            return json.loads(raw.strip())
        except json.JSONDecodeError:
            return None

    @staticmethod
    def _stdout_reader(pipe, q: queue.Queue) -> None:
        for line in pipe:
            if line.strip():
                q.put(line)

    @staticmethod
    def _stderr_drainer(pipe) -> None:
        for line in pipe:
            s = line.rstrip()
            if s:
                print(f"[Nakawari Poser Worker] {s}", flush=True)

    def start(self, ai_root: str, device: str = "cuda:0") -> Tuple[bool, str]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None and self._ready:
                if os.path.abspath(self._ai_root) == os.path.abspath(ai_root):
                    return True, self._status
                # ai_root が変更された場合は再起動
                self._stop_locked()

            py = setup_manager.venv_python(ai_root)
            if not py:
                self._status = "Not Set Up"
                return False, f"AI environment (venv) not found: {ai_root}"

            setup_manager.heal_kimodo_wrapper(ai_root)
            script = self._worker_script()
            if not os.path.isfile(script):
                return False, f"worker_server.py not found: {script}"

            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"
            if os.path.isdir(setup_manager.llmvec_dir(ai_root)):
                env["TRANSFORMERS_OFFLINE"] = "1"
                env["HF_DATASETS_OFFLINE"] = "1"
                env["HF_HUB_OFFLINE"] = "1"

            self._ready = False
            self._busy = False
            self._cancel_requested = False
            self._ai_root = ai_root
            self._status = "Starting worker..."

            try:
                self._proc = subprocess.Popen(
                    [py, "-X", "utf8", script, "--ai-root", ai_root, "--device", device],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=env,
                    **_NO_WINDOW,
                )
            except Exception as exc:
                self._proc = None
                self._status = f"Start failed: {exc}"
                return False, self._status

            self._q = queue.Queue()
            threading.Thread(target=self._stdout_reader, args=(self._proc.stdout, self._q), daemon=True).start()
            threading.Thread(target=self._stderr_drainer, args=(self._proc.stderr,), daemon=True).start()

        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            msg = self._recv(timeout=0.3)
            if msg is None:
                if self._proc is None or self._proc.poll() is not None:
                    self._status = "Worker exited on startup"
                    return False, self._status
                continue
            st = msg.get("status", "")
            if st == "ready":
                self._ready = True
                dev = msg.get("device", device)
                self._status = f"Ready ({dev})"
                return True, self._status
            if st == "error":
                err = msg.get("message", "Startup error")
                self.stop()
                self._status = f"Error: {err}"
                return False, err

        self.stop()
        self._status = "Startup timeout"
        return False, self._status

    def _stop_locked(self) -> None:
        if self._proc is not None:
            try:
                self._send({"cmd": "quit"})
            except Exception:
                pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=4)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        self._q = None
        self._ready = False
        self._busy = False
        self._cancel_requested = False
        self._status = "Stopped"

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()

    def request_cancel(self) -> None:
        self._cancel_requested = True

    def _drain_abandoned(self) -> None:
        while self._proc is not None and self._proc.poll() is None:
            msg = self._recv(timeout=0.4)
            if msg is None:
                continue
            if msg.get("status") in ("done", "error"):
                p = msg.get("path", "")
                if p and os.path.isfile(p):
                    try:
                        os.unlink(p)
                    except OSError:
                        pass
                break
        with self._lock:
            self._busy = False
            if self._ready:
                self._status = "Ready"

    def _run_request(
        self,
        ai_root: str,
        req: Dict[str, Any],
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Tuple[bool, Dict[str, Any]]:
        if not self.is_running:
            ok, msg = self.start(ai_root)
            if not ok:
                return False, {"message": msg}

        with self._lock:
            if self._busy:
                return False, {"message": "Another AI task is already running. Please wait."}
            self._busy = True
            self._cancel_requested = False

        try:
            self._send(req)
        except Exception as exc:
            with self._lock:
                self._busy = False
            return False, {"message": f"Send error: {exc}"}

        while True:
            if self._cancel_requested:
                threading.Thread(target=self._drain_abandoned, daemon=True).start()
                return False, {"message": "Cancelled by user."}

            if self._proc is None or self._proc.poll() is not None:
                with self._lock:
                    self._busy = False
                    self._ready = False
                    self._status = "Crashed"
                return False, {"message": "AI worker terminated unexpectedly. Check system console."}

            msg = self._recv(timeout=0.2)
            if msg is None:
                continue
            st = msg.get("status", "")
            if st == "progress":
                m = msg.get("message", "")
                self._status = m
                if progress_cb:
                    progress_cb(m)
            elif st == "done":
                with self._lock:
                    self._busy = False
                    self._status = "Ready"
                return True, msg
            elif st == "error":
                with self._lock:
                    self._busy = False
                    self._status = "Ready"
                return False, msg

    def estimate_pose(
        self,
        ai_root: str,
        *,
        source: str = "clipboard",
        image_path: str = "",
        sam_model_dir: str = "",
        include_hands: bool = True,
        person_index: int = 0,
        use_camera_calib: bool = True,
        use_person_detector: bool = True,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Tuple[bool, Dict[str, Any]]:
        req = {
            "cmd": "estimate_pose",
            "source": source,
            "image_path": image_path,
            "sam_model_dir": sam_model_dir,
            "include_hands": include_hands,
            "person_index": person_index,
            "use_camera_calib": use_camera_calib,
            "use_person_detector": use_person_detector,
        }
        return self._run_request(ai_root, req, progress_cb=progress_cb)

    def inbetween(
        self,
        ai_root: str,
        *,
        prompts: List[str],
        num_frames_list: List[int],
        constraints: Optional[List[Dict[str, Any]]] = None,
        seed: int = -1,
        diffusion_steps: int = 50,
        num_transition_frames: int = 5,
        model_name: str = "Kimodo-SOMA-RP-v1",
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Tuple[bool, Dict[str, Any]]:
        req = {
            "cmd": "inbetween",
            "model_name": model_name,
            "prompts": prompts,
            "num_frames_list": num_frames_list,
            "constraints": constraints or [],
            "seed": seed,
            "diffusion_steps": diffusion_steps,
            "num_transition_frames": num_transition_frames,
        }
        return self._run_request(ai_root, req, progress_cb=progress_cb)

    def unload_vram(self, ai_root: str) -> Tuple[bool, Dict[str, Any]]:
        if not self.is_running:
            return True, {}
        return self._run_request(ai_root, {"cmd": "unload"})


_CLIENT = AIMotionClient()


def get_client() -> AIMotionClient:
    return _CLIENT
