#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Nakawari Poser Worker — 常駐 Python 3.12 サブプロセス (SAM 3D Body + Kimodo SOMA)。

stdin  -> 1 行 1 JSON リクエスト
stdout -> 1 行 1 JSON レスポンス（ライブラリ出力はすべて stderr へ退避）
"""

from __future__ import annotations

import contextlib
import gc
import json
import os
import sys
import tempfile
import traceback
from typing import Any, Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

_REAL_STDOUT = sys.stdout


def _out(obj: Dict[str, Any]) -> None:
    _REAL_STDOUT.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _REAL_STDOUT.flush()


@contextlib.contextmanager
def _redirect_stdout_to_stderr():
    """サードパーティの print() が JSON パイプを汚さないよう stderr へ逃がす。"""
    old = sys.stdout
    sys.stdout = sys.stderr
    try:
        yield
    finally:
        sys.stdout = old


# ---------------------------------------------------------------------------
# MHR 抽出対象ボーン定義 (SAM 3D Body 127 関節のうち Rigify に必要な関節群)
# ---------------------------------------------------------------------------

MHR_TARGET_JOINTS: List[str] = [
    "root",
    "c_spine0", "c_spine1", "c_spine2", "c_spine3",
    "c_neck", "c_head",
    "l_clavicle", "l_uparm", "l_lowarm", "l_wrist",
    "r_clavicle", "r_uparm", "r_lowarm", "r_wrist",
    "l_upleg", "l_lowleg", "l_foot", "l_talocrural", "l_subtalar", "l_transversetarsal", "l_ball",
    "r_upleg", "r_lowleg", "r_foot", "r_talocrural", "r_subtalar", "r_transversetarsal", "r_ball",
    # Left fingers
    "l_thumb0", "l_thumb1", "l_thumb2", "l_thumb3", "l_thumb_null",
    "l_index1", "l_index2", "l_index3", "l_index_null",
    "l_middle1", "l_middle2", "l_middle3", "l_middle_null",
    "l_ring1", "l_ring2", "l_ring3", "l_ring_null",
    "l_pinky0", "l_pinky1", "l_pinky2", "l_pinky3", "l_pinky_null",
    # Right fingers
    "r_thumb0", "r_thumb1", "r_thumb2", "r_thumb3", "r_thumb_null",
    "r_index1", "r_index2", "r_index3", "r_index_null",
    "r_middle1", "r_middle2", "r_middle3", "r_middle_null",
    "r_ring1", "r_ring2", "r_ring3", "r_ring_null",
    "r_pinky0", "r_pinky1", "r_pinky2", "r_pinky3", "r_pinky_null",
]


class UnifiedWorker:
    def __init__(self, ai_root: str, device: str = "cuda:0") -> None:
        self.ai_root = ai_root
        self.device = device

        # SAM 3D Body state
        self.sam_model = None
        self.sam_cfg = None
        self.sam_est = None
        self.sam_on_gpu = False
        self.mhr_names: List[str] = []
        self.mhr_rest_coords = None   # (127, 3) numpy
        self.mhr_rest_rots = None     # (127, 3, 3) numpy

        # Camera calibration (GeoCalib) & Person detector (Faster R-CNN)
        self.geo_model = None
        self.geo_on_gpu = False
        self.geo_unavailable = False
        self.det_model = None
        self.det_on_gpu = False
        self.det_unavailable = False

        # Kimodo state
        self.kimodo_model = None
        self.kimodo_model_name = ""
        self.kimodo_on_gpu = False
        self.soma30_to_77: List[int] = []

    def _free_cuda(self) -> None:
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _offload_sam_to_cpu(self) -> None:
        offloaded = False
        if self.sam_model is not None and self.sam_on_gpu:
            _out({"status": "progress", "message": "SAM 3D Body を CPU へ退避中..."})
            self.sam_model.to("cpu")
            self.sam_on_gpu = False
            offloaded = True
        if self.geo_model is not None and self.geo_on_gpu:
            self.geo_model.to("cpu")
            self.geo_on_gpu = False
            offloaded = True
        if self.det_model is not None and self.det_on_gpu:
            self.det_model.to("cpu")
            self.det_on_gpu = False
            offloaded = True
        if offloaded:
            self._free_cuda()

    def _offload_kimodo_to_cpu(self) -> None:
        if self.kimodo_model is not None and self.kimodo_on_gpu:
            _out({"status": "progress", "message": "Kimodo を CPU へ退避中..."})
            try:
                self.kimodo_model.to("cpu")
            except Exception:
                pass
            enc = getattr(self.kimodo_model, "text_encoder", None)
            if enc is not None:
                for attr in ("llm2vec", "model", "encoder"):
                    sub = getattr(enc, attr, None)
                    if sub is not None and hasattr(sub, "to"):
                        try:
                            sub.to("cpu")
                        except Exception:
                            pass
            self.kimodo_on_gpu = False
            self._free_cuda()

    def unload_all(self) -> None:
        self._offload_sam_to_cpu()
        self._offload_kimodo_to_cpu()
        self.sam_model = None
        self.sam_est = None
        self.geo_model = None
        self.det_model = None
        self.kimodo_model = None
        self._free_cuda()

    # ------------------------------------------------------------------
    # Camera Calibration (GeoCalib) & Person Detector (Faster R-CNN)
    # ------------------------------------------------------------------

    def _ensure_geo_loaded(self) -> bool:
        if self.geo_unavailable:
            return False
        if self.geo_model is not None:
            if not self.geo_on_gpu and self.device.startswith("cuda"):
                self.geo_model.to(self.device)
                self.geo_on_gpu = True
            return True
        _out({"status": "progress", "message": "カメラ推定 (GeoCalib) を読み込み中..."})
        try:
            with _redirect_stdout_to_stderr():
                from geocalib import GeoCalib

                self.geo_model = GeoCalib(weights="pinhole").to(self.device).eval()
                self.geo_on_gpu = self.device.startswith("cuda")
            return True
        except Exception as exc:
            print(f"[GeoCalib] 利用不可 (スキップします): {exc}", file=sys.stderr, flush=True)
            self.geo_unavailable = True
            return False

    def _ensure_det_loaded(self) -> bool:
        if self.det_unavailable:
            return False
        if self.det_model is not None:
            if not self.det_on_gpu and self.device.startswith("cuda"):
                self.det_model.to(self.device)
                self.det_on_gpu = True
            return True
        _out({"status": "progress", "message": "人物検出器を読み込み中..."})
        try:
            with _redirect_stdout_to_stderr():
                from torchvision.models.detection import (
                    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
                    fasterrcnn_mobilenet_v3_large_fpn,
                )

                weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
                self.det_model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights).to(self.device).eval()
                self.det_on_gpu = self.device.startswith("cuda")
            return True
        except Exception as exc:
            print(f"[PersonDetector] 利用不可 (全体枠へフォールバック): {exc}", file=sys.stderr, flush=True)
            self.det_unavailable = True
            return False

    def _run_person_detector(self, img_rgb):
        import numpy as np
        import torch

        if not self._ensure_det_loaded() or self.det_model is None:
            return None
        try:
            ten = torch.from_numpy(img_rgb).float().permute(2, 0, 1).to(self.device) / 255.0
            with torch.no_grad():
                out = self.det_model([ten])[0]
            keep = (out["labels"] == 1) & (out["scores"] >= 0.45)
            boxes = out["boxes"][keep].detach().cpu().numpy()
            if len(boxes) == 0:
                return None
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            max_area = float(np.max(areas))
            valid = areas >= max_area * 0.03
            boxes = boxes[valid]
            areas = areas[valid]
            # 面積降順（メイン被写体を person_index=0 にする）
            order = np.argsort(-areas)
            return boxes[order].astype(np.float32)
        except Exception as exc:
            print(f"[PersonDetector] 推論エラー (全体枠へフォールバック): {exc}", file=sys.stderr, flush=True)
            return None

    def _run_geocalib(self, img_rgb):
        import math
        import numpy as np
        import torch

        if not self._ensure_geo_loaded() or self.geo_model is None:
            return None, None
        try:
            h, w = img_rgb.shape[:2]
            ten = torch.from_numpy(img_rgb).float().permute(2, 0, 1).to(self.device) / 255.0
            with torch.no_grad():
                gres = self.geo_model.calibrate(ten)
            cam = gres["camera"]
            grav = gres["gravity"]

            K = cam.K[0].detach().cpu().clone().float()
            f_val = float(K[1, 1].item())
            max_side = float(max(h, w))
            f_val = max(0.35 * max_side, min(4.0 * max_side, f_val))
            K[0, 0] = f_val
            K[1, 1] = f_val
            cam_int = K.unsqueeze(0)  # [1, 3, 3]

            R_geo = grav.R[0].detach().cpu().numpy().astype(np.float64)
            # OpenCV カメラ座標 (Y下, Z前) <-> MHR 生座標 (Y上, Z後) の変換 F = diag(1, -1, -1)
            # 検証済: OpenCV で R_geo.T @ u_cam = [0, -1, 0] -> MHR では (F @ R_geo.T @ F) @ u_mhr = [0, +1, 0]
            F_flip = np.diag([1.0, -1.0, -1.0])
            R_grav_mhr = F_flip @ R_geo.T @ F_flip

            vfov_deg = math.degrees(float(cam.vfov[0].detach().cpu().item()))
            roll_deg = math.degrees(float(grav.roll[0].detach().cpu().item()))
            pitch_deg = math.degrees(float(grav.pitch[0].detach().cpu().item()))
            unc_deg = math.degrees(float(gres["gravity_uncertainty"][0].detach().cpu().item()))
            cam_meta = {
                "calibrated": True,
                "focal_length": float(f_val),
                "vfov_deg": float(vfov_deg),
                "roll_deg": float(roll_deg),
                "pitch_deg": float(pitch_deg),
                "gravity_unc_deg": float(unc_deg),
                "R_grav_mhr": [[float(v) for v in row] for row in R_grav_mhr],
            }
            return cam_int, cam_meta
        except Exception as exc:
            print(f"[GeoCalib] 推論エラー (既定 FoV へフォールバック): {exc}", file=sys.stderr, flush=True)
            return None, None

    @staticmethod
    def _estimate_feet_visibility(kp2d, width: int, height: int) -> Dict[str, Any]:
        """mhr70 2D キーポイント投影位置から左右の膝・足が画像内に映っているか判定する。"""
        if kp2d is None or len(kp2d) < 21:
            return {
                "left_knee": True, "right_knee": True,
                "left_foot": True, "right_foot": True,
                "any_foot": True, "both_feet": True,
            }

        def _in_box(idx: int, margin_x: float = 0.02, margin_y_bottom: float = 0.025) -> bool:
            x, y = float(kp2d[idx][0]), float(kp2d[idx][1])
            return (
                -margin_x * width <= x <= (1.0 + margin_x) * width
                and -0.02 * height <= y <= (1.0 + margin_y_bottom) * height
            )

        l_knee = _in_box(11, margin_y_bottom=0.01)
        r_knee = _in_box(12, margin_y_bottom=0.01)

        l_ankle = _in_box(13, margin_y_bottom=0.01)
        l_sole_cnt = sum(_in_box(i, margin_y_bottom=0.03) for i in (15, 16, 17))
        l_foot = bool(l_ankle and l_sole_cnt >= 2)

        r_ankle = _in_box(14, margin_y_bottom=0.01)
        r_sole_cnt = sum(_in_box(i, margin_y_bottom=0.03) for i in (18, 19, 20))
        r_foot = bool(r_ankle and r_sole_cnt >= 2)

        return {
            "left_knee": l_knee,
            "right_knee": r_knee,
            "left_foot": l_foot,
            "right_foot": r_foot,
            "any_foot": bool(l_foot or r_foot),
            "both_feet": bool(l_foot and r_foot),
        }

    # ------------------------------------------------------------------
    # SAM 3D Body
    # ------------------------------------------------------------------

    def _ensure_sam_loaded(self, sam_model_dir: str) -> None:
        import torch

        self._offload_kimodo_to_cpu()

        if self.sam_model is not None:
            if not self.sam_on_gpu and self.device.startswith("cuda"):
                _out({"status": "progress", "message": "SAM 3D Body を GPU へ復帰中..."})
                self.sam_model.to(self.device)
                self.sam_on_gpu = True
            return

        repo_dir = os.path.join(self.ai_root, "repos", "sam-3d-body")
        if repo_dir not in sys.path and os.path.isdir(repo_dir):
            sys.path.insert(0, repo_dir)

        ckpt_path = os.path.join(sam_model_dir, "model.ckpt")
        mhr_path = os.path.join(sam_model_dir, "mhr_model.pt")
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"SAM 3D Body model.ckpt が見つかりません: {ckpt_path}")
        if not os.path.isfile(mhr_path):
            raise FileNotFoundError(f"MHR モデル mhr_model.pt が見つかりません: {mhr_path}")

        _out({"status": "progress", "message": "SAM 3D Body を読み込み中..."})
        with _redirect_stdout_to_stderr():
            from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body

            model, cfg = load_sam_3d_body(
                checkpoint_path=ckpt_path,
                device=self.device,
                mhr_path=mhr_path,
            )
            est = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)

            hp = model.head_pose
            sk = hp.mhr.character_torch.skeleton
            self.mhr_names = list(sk.joint_names)

            with torch.no_grad():
                dev = torch.device(self.device)
                _, jc0, jr0 = hp.mhr_forward(
                    global_trans=torch.zeros(1, 3, device=dev),
                    global_rot=torch.zeros(1, 3, device=dev),
                    body_pose_params=torch.zeros(1, 130, device=dev),
                    hand_pose_params=None,
                    scale_params=torch.zeros(1, 28, device=dev),
                    shape_params=torch.zeros(1, 45, device=dev),
                    expr_params=torch.zeros(1, 72, device=dev),
                    return_joint_coords=True,
                    return_joint_rotations=True,
                )
            self.mhr_rest_coords = jc0[0].detach().cpu().numpy()
            self.mhr_rest_rots = jr0[0].detach().cpu().numpy()

        self.sam_model = model
        self.sam_cfg = cfg
        self.sam_est = est
        self.sam_on_gpu = self.device.startswith("cuda")

    def _load_image_rgb(self, req: Dict[str, Any]):
        import cv2
        import numpy as np
        from PIL import Image

        source = req.get("source", "file")
        if source == "clipboard":
            from PIL import ImageGrab

            clip = ImageGrab.grabclipboard()
            if clip is None:
                raise RuntimeError("クリップボードに画像がありません。スクショや画像をコピーしてから実行してください。")
            if isinstance(clip, list):
                # エクスプローラで画像ファイルを Ctrl+C した場合
                img_path = None
                for p in clip:
                    if isinstance(p, str) and os.path.isfile(p):
                        ext = os.path.splitext(p)[1].lower()
                        if ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"):
                            img_path = p
                            break
                if not img_path:
                    raise RuntimeError("クリップボード内のファイルは対応画像形式ではありません。")
                pil_img = Image.open(img_path).convert("RGB")
                return np.array(pil_img, dtype=np.uint8), os.path.basename(img_path)
            if isinstance(clip, Image.Image):
                return np.array(clip.convert("RGB"), dtype=np.uint8), "clipboard"
            raise RuntimeError("クリップボードの内容を画像として読み込めませんでした。")

        img_path = (req.get("image_path") or "").strip()
        if not img_path or not os.path.isfile(img_path):
            raise FileNotFoundError(f"画像ファイルが見つかりません: {img_path}")
        # Windows の日本語パス対応のため PIL 経由で確実に読み込む
        pil_img = Image.open(img_path).convert("RGB")
        arr = np.array(pil_img, dtype=np.uint8)
        # 極端に大きい画像は推論速度向上のため長辺 1600px 以内に縮小
        h, w = arr.shape[:2]
        max_side = max(h, w)
        if max_side > 1600:
            scale = 1600.0 / max_side
            arr = cv2.resize(arr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        return arr, os.path.basename(img_path)

    def handle_estimate_pose(self, req: Dict[str, Any]) -> None:
        import numpy as np
        import roma
        import torch

        sam_dir = req.get("sam_model_dir") or os.path.join(self.ai_root, "models", "sam3d_body")
        include_hands = bool(req.get("include_hands", True))
        person_index = int(req.get("person_index", 0))
        use_camera_calib = bool(req.get("use_camera_calib", True))
        use_person_detector = bool(req.get("use_person_detector", True))

        self._ensure_sam_loaded(sam_dir)
        img_rgb, label = self._load_image_rgb(req)
        img_h, img_w = img_rgb.shape[:2]

        boxes = None
        if use_person_detector:
            _out({"status": "progress", "message": f"人物検出中 ({label})..."})
            boxes = self._run_person_detector(img_rgb)

        cam_int = None
        cam_meta: Dict[str, Any] = {
            "calibrated": False,
            "focal_length": 0.0,
            "vfov_deg": 0.0,
            "roll_deg": 0.0,
            "pitch_deg": 0.0,
            "gravity_unc_deg": 90.0,
            "R_grav_mhr": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
        if use_camera_calib:
            _out({"status": "progress", "message": f"カメラ角度・画角推定中 ({label})..."})
            cam_int, est_meta = self._run_geocalib(img_rgb)
            if est_meta is not None:
                cam_meta = est_meta

        _out({"status": "progress", "message": f"ポーズ推定中 ({label})..."})
        with _redirect_stdout_to_stderr():
            inf_type = "full" if include_hands else "body"
            outs = self.sam_est.process_one_image(
                img_rgb,
                bboxes=boxes,
                cam_int=cam_int,
                inference_type=inf_type,
            )

        if not outs:
            raise RuntimeError("画像から人物を検出できませんでした。")

        pidx = max(0, min(person_index, len(outs) - 1))
        o = outs[pidx]

        # SAM 3D Body が実際に使用した焦点距離・カメラ並進・画像サイズを cam_meta へ統合
        cam_meta["img_width"] = int(img_w)
        cam_meta["img_height"] = int(img_h)
        sam_fl = float(np.asarray(o.get("focal_length", 0.0)).reshape(-1)[0]) if o.get("focal_length") is not None else 0.0
        if sam_fl > 1.0:
            cam_meta["focal_length"] = sam_fl
        if cam_meta.get("focal_length", 0.0) > 1.0 and img_h > 0:
            import math
            cam_meta["vfov_deg"] = math.degrees(2.0 * math.atan(img_h / (2.0 * float(cam_meta["focal_length"]))))
        if o.get("pred_cam_t") is not None:
            cam_meta["pred_cam_t"] = [float(x) for x in np.asarray(o["pred_cam_t"]).reshape(-1)[:3]]

        feet_visibility = self._estimate_feet_visibility(o.get("pred_keypoints_2d"), img_w, img_h)

        # 公式 sam-3d-body のバグ回避: Hand Decoder 統合後の mhr_model_params から
        # 127 関節の正確な位置と回転を再評価する
        hp = self.sam_model.head_pose
        dev = torch.device(self.device)
        mp = torch.from_numpy(o["mhr_model_params"]).unsqueeze(0).to(dev)
        sp = torch.from_numpy(o["shape_params"]).unsqueeze(0).to(dev)
        ep = torch.from_numpy(o["expr_params"]).unsqueeze(0).to(dev)
        with torch.no_grad():
            _, skel_state = hp.mhr(sp, mp, ep)
            rcoords, rquats, _ = torch.split(skel_state, [3, 4, 1], dim=2)
            rrots = roma.unitquat_to_rotmat(rquats)[0].detach().cpu().numpy()
            rcoords = (rcoords / 100.0)[0].detach().cpu().numpy()

        # 対象関節だけ軽量にパッキング (rest_pos, posed_pos, delta_rot = rrots @ jr0.T)
        name_to_idx = {n: i for i, n in enumerate(self.mhr_names)}
        rest_pos: Dict[str, List[float]] = {}
        posed_pos: Dict[str, List[float]] = {}
        delta_rots: Dict[str, List[List[float]]] = {}

        for jn in MHR_TARGET_JOINTS:
            idx = name_to_idx.get(jn)
            if idx is None:
                continue
            rest_pos[jn] = [float(x) for x in self.mhr_rest_coords[idx]]
            posed_pos[jn] = [float(x) for x in rcoords[idx]]
            delta = rrots[idx] @ self.mhr_rest_rots[idx].T
            delta_rots[jn] = [[float(v) for v in row] for row in delta]

        _out({
            "status": "done",
            "cmd": "estimate_pose",
            "label": label,
            "num_persons": len(outs),
            "person_index": pidx,
            "camera": cam_meta,
            "feet_visibility": feet_visibility,
            "rest_pos": rest_pos,
            "posed_pos": posed_pos,
            "delta_rots": delta_rots,
        })

    # ------------------------------------------------------------------
    # Kimodo SOMA
    # ------------------------------------------------------------------

    def _ensure_kimodo_loaded(self, model_name: str) -> None:
        self._offload_sam_to_cpu()

        if self.kimodo_model is not None and self.kimodo_model_name == model_name:
            if not self.kimodo_on_gpu and self.device.startswith("cuda"):
                _out({"status": "progress", "message": "Kimodo を GPU へ復帰中..."})
                try:
                    self.kimodo_model.to(self.device)
                except Exception:
                    pass
                self.kimodo_on_gpu = True
            return

        _out({"status": "progress", "message": f"{model_name} を読み込み中..."})
        llmvec_dir = os.path.join(self.ai_root, "models", "llm2vec")
        if os.path.isdir(llmvec_dir):
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["HF_DATASETS_OFFLINE"] = "1"
            os.environ["HF_HUB_OFFLINE"] = "1"

        with _redirect_stdout_to_stderr():
            from kimodo import load_model

            model = load_model(model_name, device=self.device)
            sk30 = model.skeleton
            sk77 = sk30.somaskel77
            names77 = list(sk77.bone_order_names)
            self.soma30_to_77 = [names77.index(nm) for nm in sk30.bone_order_names]

        self.kimodo_model = model
        self.kimodo_model_name = model_name
        self.kimodo_on_gpu = self.device.startswith("cuda")

    def handle_inbetween(self, req: Dict[str, Any]) -> None:
        import numpy as np

        model_name = req.get("model_name") or "Kimodo-SOMA-RP-v1"
        prompts = req.get("prompts") or ["A person moves naturally."]
        num_frames_list = req.get("num_frames_list") or [60]
        seed = req.get("seed")
        diffusion_steps = int(req.get("diffusion_steps", 50))
        num_transition_frames = int(req.get("num_transition_frames", 5))
        constraints_data = req.get("constraints")  # list[dict] or None

        self._ensure_kimodo_loaded(model_name)

        texts = [p.strip() + ("" if p.strip().endswith(".") else ".") for p in prompts]
        frames_list = [max(2, int(n)) for n in num_frames_list]

        with _redirect_stdout_to_stderr():
            from kimodo.constraints import load_constraints_lst
            from kimodo.tools import seed_everything

            if seed is not None and int(seed) >= 0:
                seed_everything(int(seed))

            constraint_lst = []
            tmp_con = None
            if constraints_data:
                try:
                    fd, tmp_con = tempfile.mkstemp(suffix=".json", prefix="nakawari_kimodo_con_")
                    with os.fdopen(fd, "w", encoding="utf-8") as f:
                        json.dump(constraints_data, f)
                    constraint_lst = load_constraints_lst(tmp_con, self.kimodo_model.skeleton)
                finally:
                    if tmp_con and os.path.exists(tmp_con):
                        try:
                            os.unlink(tmp_con)
                        except OSError:
                            pass

            _out({
                "status": "progress",
                "message": f"Kimodo 推論中 ({sum(frames_list)}f @30fps / {diffusion_steps} steps)...",
            })
            output = self.kimodo_model(
                texts,
                frames_list,
                constraint_lst=constraint_lst,
                num_denoising_steps=diffusion_steps,
                num_samples=1,
                multi_prompt=True,
                num_transition_frames=num_transition_frames,
                post_processing=True,
                return_numpy=True,
            )

        # SOMA 30 関節だけをコンパクトな npz に保存して返す
        idx77 = np.array(self.soma30_to_77, dtype=np.int64)
        grot30 = output["global_rot_mats"][0][:, idx77, :, :].astype(np.float32)  # (T, 30, 3, 3)
        ppos30 = output["posed_joints"][0][:, idx77, :].astype(np.float32)        # (T, 30, 3)
        sk30 = self.kimodo_model.skeleton
        neutral30 = sk30.neutral_joints.detach().cpu().numpy().astype(np.float32) # (30, 3)
        names30 = np.array(list(sk30.bone_order_names))

        fd, out_path = tempfile.mkstemp(suffix=".npz", prefix="nakawari_kimodo_out_")
        os.close(fd)
        np.savez_compressed(
            out_path,
            global_rot_mats=grot30,
            posed_joints=ppos30,
            neutral_joints=neutral30,
            joint_names=names30,
            fps=np.array([float(self.kimodo_model.fps)], dtype=np.float32),
        )

        _out({
            "status": "done",
            "cmd": "inbetween",
            "path": out_path,
            "fps": float(self.kimodo_model.fps),
            "num_frames": int(grot30.shape[0]),
        })


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Nakawari Poser Unified AI Motion Worker")
    parser.add_argument("--ai-root", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    try:
        import torch
        device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    except Exception as exc:
        _out({"status": "error", "message": f"PyTorch の読み込みに失敗しました: {exc}"})
        sys.exit(1)

    worker = UnifiedWorker(ai_root=args.ai_root, device=device)
    _out({"status": "ready", "device": device, "ai_root": args.ai_root})

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError as exc:
            _out({"status": "error", "message": f"JSON 解析エラー: {exc}"})
            continue

        cmd = req.get("cmd", "")
        try:
            if cmd == "ping":
                _out({"status": "pong"})
            elif cmd == "status":
                _out({
                    "status": "ok",
                    "sam_loaded": worker.sam_model is not None,
                    "sam_on_gpu": worker.sam_on_gpu,
                    "kimodo_loaded": worker.kimodo_model is not None,
                    "kimodo_on_gpu": worker.kimodo_on_gpu,
                })
            elif cmd == "unload":
                worker.unload_all()
                _out({"status": "done", "cmd": "unload"})
            elif cmd == "estimate_pose":
                worker.handle_estimate_pose(req)
            elif cmd == "inbetween":
                worker.handle_inbetween(req)
            elif cmd == "quit":
                worker.unload_all()
                _out({"status": "bye"})
                break
            else:
                _out({"status": "error", "message": f"未知のコマンド: {cmd}"})
        except Exception as exc:
            _out({
                "status": "error",
                "cmd": cmd,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            })


if __name__ == "__main__":
    main()
