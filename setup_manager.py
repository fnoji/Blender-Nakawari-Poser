# -*- coding: utf-8 -*-
"""Nakawari Poser — Blender 上からのワンクリック環境構築・安全リセット管理。"""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import sys
import threading
import traceback
from typing import Callable, Dict, List, Optional, Tuple

_NO_WINDOW = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
_SENTINEL_NAME = ".nakawari_ai_install_complete"
_WRAPPER_PLACEHOLDER = "path_to_your_Llama_text-encoders"
_LLMVEC_REPO = "Aero-Ex/KIMODO-Meta3_llm2vec_NF4"
_KIMODO_REPO = "nvidia/Kimodo-SOMA-RP-v1"
_SAM3D_REPO = "https://github.com/facebookresearch/sam-3d-body.git"

_state: Dict[str, object] = {
    "running": False,
    "status": "",
    "error": "",
    "done": False,
    "progress": 0.0,
    "log_tail": [],
}
_lock = threading.Lock()


def default_ai_root() -> str:
    return os.path.join(os.path.expanduser("~"), ".nakawari-ai")


def venv_dir(ai_root: str) -> str:
    return os.path.join(ai_root, "venv")


def venv_python(ai_root: str) -> str:
    vdir = venv_dir(ai_root)
    for rel in ("Scripts/python.exe", "bin/python3", "bin/python"):
        p = os.path.join(vdir, rel)
        if os.path.isfile(p):
            return p
    return ""


def sam_model_dir(ai_root: str, custom_dir: str = "") -> str:
    c = (custom_dir or "").strip()
    if c:
        return os.path.abspath(os.path.expanduser(c))
    return os.path.join(ai_root, "models", "sam3d_body")


def llmvec_dir(ai_root: str) -> str:
    return os.path.join(ai_root, "models", "llm2vec")


def sam_repo_dir(ai_root: str) -> str:
    return os.path.join(ai_root, "repos", "sam-3d-body")


def is_venv_ready(ai_root: str) -> bool:
    py = venv_python(ai_root)
    sentinel = os.path.join(venv_dir(ai_root), _SENTINEL_NAME)
    return bool(py) and os.path.isfile(sentinel)


def is_sam_ready(ai_root: str, custom_sam_dir: str = "") -> bool:
    sdir = sam_model_dir(ai_root, custom_sam_dir)
    return (
        os.path.isfile(os.path.join(sdir, "model.ckpt"))
        and os.path.isfile(os.path.join(sdir, "mhr_model.pt"))
        and os.path.isdir(os.path.join(sam_repo_dir(ai_root), "sam_3d_body"))
    )


def is_kimodo_ready(ai_root: str) -> bool:
    return is_venv_ready(ai_root) and os.path.isdir(llmvec_dir(ai_root))


def is_installing() -> bool:
    with _lock:
        return bool(_state["running"])


def get_install_state() -> Tuple[bool, str, str, float]:
    with _lock:
        return (
            bool(_state["running"]),
            str(_state["status"]),
            str(_state["error"]),
            float(_state["progress"]),
        )


def _log(msg: str, progress: Optional[float] = None) -> None:
    print(f"[Nakawari Poser Setup] {msg}", flush=True)
    with _lock:
        _state["status"] = msg
        if progress is not None:
            _state["progress"] = max(0.0, min(1.0, float(progress)))
        tail = list(_state["log_tail"])
        tail.append(msg)
        _state["log_tail"] = tail[-15:]


def _build_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = os.environ.copy()
    local_bin = os.path.join(os.path.expanduser("~"), ".local", "bin")
    path_parts = [p for p in env.get("PATH", "").split(os.pathsep) if p]
    if os.path.isdir(local_bin) and local_bin not in path_parts:
        path_parts.insert(0, local_bin)
    env["PATH"] = os.pathsep.join(path_parts)
    if not env.get("HOME"):
        env["HOME"] = os.path.expanduser("~")
    if extra:
        env.update(extra)
    return env


def _find_uv() -> str:
    env = _build_env()
    found = shutil.which("uv", path=env["PATH"])
    if found:
        return found
    cand = os.path.join(os.path.expanduser("~"), ".local", "bin", "uv.exe" if os.name == "nt" else "uv")
    return cand if os.path.isfile(cand) else ""


def _find_system_python() -> str:
    blender_py = os.path.realpath(sys.executable)
    env = _build_env()
    for name in ("python3.12", "python3.11", "python3.10", "python3", "python"):
        found = shutil.which(name, path=env["PATH"])
        if not found:
            continue
        if os.name == "nt" and "windowsapps" in found.lower():
            continue
        if os.path.realpath(found) == blender_py:
            continue
        try:
            r = subprocess.run(
                [found, "-c", "import sys; print(sys.version_info.major, sys.version_info.minor)"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=5, **_NO_WINDOW,
            )
            parts = r.stdout.strip().split()
            if len(parts) == 2 and int(parts[0]) == 3 and 10 <= int(parts[1]) <= 12:
                return found
        except Exception:
            pass
    return ""


def _max_gpu_compute_cap() -> Tuple[int, int]:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=5, env=_build_env(), **_NO_WINDOW,
        )
        if r.returncode != 0:
            return (0, 0)
        best = (0, 0)
        for line in r.stdout.strip().splitlines():
            p = line.strip().split(".")
            if len(p) == 2:
                cap = (int(p[0]), int(p[1]))
                if cap > best:
                    best = cap
        return best
    except Exception:
        return (0, 0)


def _run_cmd(cmd: List[str], label: str, env: Optional[Dict[str, str]] = None) -> None:
    _log(f"{label}...")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=_build_env(env),
        **_NO_WINDOW,
    )
    last_lines: List[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        s = line.strip()
        if s:
            print(f"[Nakawari Poser Setup] {s}", flush=True)
            last_lines.append(s)
            if len(last_lines) > 8:
                last_lines.pop(0)
    proc.wait()
    if proc.returncode != 0:
        detail = last_lines[-1] if last_lines else f"exit {proc.returncode}"
        raise RuntimeError(f"{label} に失敗しました: {detail}")


def find_kimodo_wrapper(ai_root: str) -> str:
    vdir = venv_dir(ai_root)
    rel = os.path.join("kimodo", "model", "llm2vec", "llm2vec_wrapper.py")
    for pat in (
        os.path.join(vdir, "Lib", "site-packages", rel),
        os.path.join(vdir, "lib", "python*", "site-packages", rel),
    ):
        hits = glob.glob(pat)
        if hits:
            return hits[0]
    return ""


def heal_kimodo_wrapper(ai_root: str) -> bool:
    """llm2vec_wrapper.py のローカルパスを現在の ai_root/models/llm2vec に整合させる。"""
    ldir = llmvec_dir(ai_root)
    if not os.path.isdir(ldir):
        return False
    wrapper = find_kimodo_wrapper(ai_root)
    if not wrapper or not os.path.isfile(wrapper):
        return False
    try:
        with open(wrapper, encoding="utf-8") as f:
            txt = f.read()
    except OSError:
        return False

    safe = ldir.replace("\\", "\\\\")
    if _WRAPPER_PLACEHOLDER in txt:
        patched = txt.replace(_WRAPPER_PLACEHOLDER, safe, 1)
    else:
        m = re.search(r'(custom_path\s*=\s*r?")([^"]*)(")', txt)
        if not m or os.path.isdir(m.group(2)):
            return False
        patched = txt[:m.start(2)] + safe + txt[m.end(2):]

    try:
        with open(wrapper, "w", encoding="utf-8") as f:
            f.write(patched)
        return True
    except OSError:
        return False


def _is_safe_venv_path(path: str) -> bool:
    """venv フォルダのみを安全に削除できるよう保護パスを厳格チェックする。"""
    if not path or not path.strip():
        return False
    real = os.path.realpath(os.path.abspath(os.path.expanduser(path)))
    if not os.path.isdir(real):
        return False
    home = os.path.realpath(os.path.expanduser("~"))
    if real == home or real == os.path.dirname(real):
        return False
    if os.path.basename(real).lower() not in ("venv", ".nakawari-ai-venv"):
        return False
    entries = set(os.listdir(real))
    return bool(entries & {"pyvenv.cfg", "Scripts", "bin", _SENTINEL_NAME}) or not entries


def reset_venv_only(ai_root: str) -> None:
    """models/ と repos/ を保持したまま venv/ のみを安全削除する。"""
    vdir = venv_dir(ai_root)
    if not os.path.isdir(vdir):
        return
    if not _is_safe_venv_path(vdir):
        raise RuntimeError(f"安全ガードにより削除を中止しました: {vdir}")
    shutil.rmtree(vdir)


def start_auto_setup(
    ai_root: str,
    hf_token: str = "",
    sam_custom_dir: str = "",
    on_finished: Optional[Callable[[bool, str], None]] = None,
) -> bool:
    with _lock:
        if _state["running"]:
            return False
        _state.update(running=True, status="セットアップ開始...", error="", done=False, progress=0.02, log_tail=[])

    def _worker() -> None:
        try:
            os.makedirs(ai_root, exist_ok=True)
            os.makedirs(os.path.join(ai_root, "models"), exist_ok=True)
            os.makedirs(os.path.join(ai_root, "repos"), exist_ok=True)

            vdir = venv_dir(ai_root)
            uv_exe = _find_uv()

            if not venv_python(ai_root):
                if uv_exe:
                    _log("uv で Python 3.12 専用 venv を作成中", 0.08)
                    _run_cmd([uv_exe, "venv", "--python", "3.12", "--seed", vdir], "venv 作成 (uv)")
                else:
                    sys_py = _find_system_python()
                    if not sys_py:
                        raise RuntimeError("Python 3.10〜3.12 または uv が見つかりません。")
                    _log(f"{sys_py} で venv を作成中", 0.08)
                    _run_cmd([sys_py, "-m", "venv", vdir], "venv 作成")

            py = venv_python(ai_root)
            if not py:
                raise RuntimeError("venv 内の python 実行ファイルが見つかりません。")

            def _pip_install(args: List[str], label: str, extra_env: Optional[Dict[str, str]] = None) -> None:
                if uv_exe:
                    _run_cmd([uv_exe, "pip", "install", "--python", py, *args], label, env=extra_env)
                else:
                    _run_cmd([py, "-m", "pip", "install", *args], label, env=extra_env)

            cap = _max_gpu_compute_cap()
            torch_idx = "https://download.pytorch.org/whl/cu128" if cap >= (12, 0) else "https://download.pytorch.org/whl/cu124"
            _log(f"PyTorch CUDA を導入中 (GPU sm_{cap[0]}{cap[1]})", 0.18)
            _pip_install(["torch", "torchvision", "--index-url", torch_idx], "PyTorch / torchvision 導入")

            # Python バージョンタグ取得
            r = subprocess.run(
                [py, "-c", "import sys; print(f'cp{sys.version_info.major}{sys.version_info.minor}')"],
                capture_output=True, text=True, timeout=5, **_NO_WINDOW,
            )
            py_tag = r.stdout.strip() or "cp312"
            wheel_url = (
                "https://github.com/Aero-Ex/kimodo/releases/download/v1.0.0/"
                f"motion_correction-1.0.0-{py_tag}-{py_tag}-win_amd64.whl"
            )

            _log("SAM 3D Body ＆ Kimodo 共通依存を導入中", 0.35)
            _pip_install(
                [
                    wheel_url,
                    "bitsandbytes>=0.46.1",
                    "safetensors",
                    "psutil",
                    "huggingface_hub",
                    "opencv-python-headless",
                    "einops",
                    "timm",
                    "roma",
                    "yacs",
                    "omegaconf",
                    "pytorch-lightning",
                    "scikit-image",
                    "scipy",
                    "braceexpand",
                    "pycocotools",
                    "termcolor",
                    "fvcore",
                    "iopath",
                    "submitit",
                    "kornia",
                    "git+https://github.com/cvg/GeoCalib.git",
                ],
                "依存パッケージ導入",
            )

            _log("Kimodo (SOMA) を導入中", 0.55)
            _pip_install(
                [
                    "git+https://github.com/Aero-Ex/kimodo.git",
                    "git+https://github.com/nv-tlabs/kimodo-viser.git",
                ],
                "Kimodo 導入",
                extra_env={"SKIP_MOTION_CORRECTION_IN_SETUP": "1"},
            )

            # sam-3d-body リポジトリ取得
            rdir = sam_repo_dir(ai_root)
            if not os.path.isdir(os.path.join(rdir, "sam_3d_body")):
                _log("sam-3d-body 推論コードを取得中", 0.65)
                _run_cmd(["git", "clone", "--depth", "1", _SAM3D_REPO, rdir], "sam-3d-body 取得")

            # LLM2Vec + Kimodo-SOMA-RP-v1 モデル取得
            ldir = llmvec_dir(ai_root)
            if not os.path.isfile(os.path.join(ldir, "config.json")):
                _log("Kimodo LLM2Vec モデルを取得中", 0.75)
                os.makedirs(ldir, exist_ok=True)
                _run_cmd(
                    [
                        py, "-c",
                        "import os; from huggingface_hub import snapshot_download; "
                        "snapshot_download(repo_id=os.environ['_REPO'], local_dir=os.environ['_DIR'], "
                        "token=os.environ.get('_TOK') or None)",
                    ],
                    "LLM2Vec ダウンロード",
                    env={"_REPO": _LLMVEC_REPO, "_DIR": ldir, "_TOK": hf_token},
                )
            heal_kimodo_wrapper(ai_root)

            _log("Kimodo-SOMA-RP-v1 ウェイトを確認中", 0.88)
            _run_cmd(
                [
                    py, "-c",
                    "import os; from huggingface_hub import snapshot_download; "
                    "snapshot_download(repo_id=os.environ['_REPO'], token=os.environ.get('_TOK') or None)",
                ],
                "Kimodo-SOMA-RP-v1 取得",
                env={"_REPO": _KIMODO_REPO, "_TOK": hf_token},
            )

            # SAM 3D Body モデルが未配置かつ HF トークンがある場合のみ取得を試行
            sdir = sam_model_dir(ai_root, sam_custom_dir)
            if not os.path.isfile(os.path.join(sdir, "model.ckpt")) and hf_token:
                _log("SAM 3D Body ウェイトを Hugging Face から取得中", 0.94)
                os.makedirs(sdir, exist_ok=True)
                _run_cmd(
                    [
                        py, "-c",
                        "import os, shutil; from huggingface_hub import snapshot_download; "
                        "d = snapshot_download(repo_id='facebook/sam-3d-body-dinov3', token=os.environ['_TOK']); "
                        "dst = os.environ['_DIR']; "
                        "shutil.copy2(os.path.join(d, 'model.ckpt'), os.path.join(dst, 'model.ckpt')); "
                        "shutil.copy2(os.path.join(d, 'model_config.yaml'), os.path.join(dst, 'model_config.yaml')); "
                        "shutil.copy2(os.path.join(d, 'assets', 'mhr_model.pt'), os.path.join(dst, 'mhr_model.pt'))",
                    ],
                    "SAM 3D Body 取得",
                    env={"_DIR": sdir, "_TOK": hf_token},
                )

            with open(os.path.join(vdir, _SENTINEL_NAME), "w", encoding="utf-8") as f:
                f.write("ok\n")

            _log("セットアップ完了", 1.0)
            with _lock:
                _state["done"] = True
            if on_finished:
                on_finished(True, "AI 環境のセットアップが完了しました。")
        except Exception as exc:
            print(f"[Nakawari Poser Setup] ERROR:\n{traceback.format_exc()}", flush=True)
            with _lock:
                _state["error"] = str(exc)
            if on_finished:
                on_finished(False, str(exc))
        finally:
            with _lock:
                _state["running"] = False

    threading.Thread(target=_worker, daemon=True).start()
    return True
