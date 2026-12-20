# -*- coding: utf-8 -*-
"""Nakawari Poser — 推定カメラの通常 Camera インポート ＆ Dolly Camera Rig リターゲット。"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

_DEFAULT_CAM_NAME = "AI_Pose_Camera"
_DOLLY_RIG_IDS = {"dolly_rig", "crane_rig"}


# ---------------------------------------------------------------------------
# 共通ヘルパー
# ---------------------------------------------------------------------------

def _is_dolly_rig_obj(obj: Optional[bpy.types.Object]) -> bool:
    if obj is None:
        return False
    if obj.type == "ARMATURE":
        rid = str(obj.get("rig_id", "")).lower()
        if rid in _DOLLY_RIG_IDS:
            return True
        bones = obj.data.bones
        return all(nm in bones for nm in ("Root", "Camera", "Camera_Offset", "Aim"))
    return False


def resolve_dolly_rig_and_cam(
    obj: Optional[bpy.types.Object],
) -> Tuple[Optional[bpy.types.Object], Optional[bpy.types.Object]]:
    """Dolly/Crane Camera Rig オブジェクト（または子カメラ）から (rig, cam) を解決する。"""
    if obj is None:
        return None, None
    if _is_dolly_rig_obj(obj):
        for child in obj.children:
            if child.type == "CAMERA":
                return obj, child
        return obj, None
    if obj.type == "CAMERA" and obj.parent is not None and _is_dolly_rig_obj(obj.parent):
        return obj.parent, obj
    return None, None


def _set_pbone_rotation_local(pb: bpy.types.PoseBone, rot3: Matrix) -> None:
    q = rot3.to_quaternion().normalized()
    if pb.rotation_mode == "QUATERNION":
        pb.rotation_quaternion = q
    elif pb.rotation_mode == "AXIS_ANGLE":
        ax, ang = q.to_axis_angle()
        pb.rotation_axis_angle = (ang, ax.x, ax.y, ax.z)
    else:
        pb.rotation_euler = q.to_euler(pb.rotation_mode)


def _zero_pbone_rotation(pb: bpy.types.PoseBone) -> None:
    if pb.rotation_mode == "QUATERNION":
        pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
    elif pb.rotation_mode == "AXIS_ANGLE":
        pb.rotation_axis_angle = (0.0, 0.0, 1.0, 0.0)
    else:
        pb.rotation_euler = (0.0, 0.0, 0.0)


def _set_pbone_world_pos(
    context: bpy.types.Context,
    rig: bpy.types.Object,
    pb: bpy.types.PoseBone,
    world_pos: Vector,
) -> None:
    """rig.matrix_world や親ボーン (Root) の変換を含めて pb.head を world_pos へ一致させる。"""
    context.view_layer.update()
    pos_arm = rig.matrix_world.inverted() @ world_pos
    cur_rot = pb.matrix.to_3x3().normalized()
    desired = Matrix.Translation(pos_arm) @ cur_rot.to_4x4()
    local_mat = rig.convert_space(pose_bone=pb, matrix=desired, from_space="POSE", to_space="LOCAL")
    pb.location = local_mat.to_translation()


def _keyframe_pbone_rot(pb: bpy.types.PoseBone, frame: int) -> None:
    if pb.rotation_mode == "QUATERNION":
        pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)
    elif pb.rotation_mode == "AXIS_ANGLE":
        pb.keyframe_insert(data_path="rotation_axis_angle", frame=frame)
    else:
        pb.keyframe_insert(data_path="rotation_euler", frame=frame)


def _keyframe_obj_transform(obj: bpy.types.Object, frame: int) -> None:
    obj.keyframe_insert(data_path="location", frame=frame)
    if obj.rotation_mode == "QUATERNION":
        obj.keyframe_insert(data_path="rotation_quaternion", frame=frame)
    elif obj.rotation_mode == "AXIS_ANGLE":
        obj.keyframe_insert(data_path="rotation_axis_angle", frame=frame)
    else:
        obj.keyframe_insert(data_path="rotation_euler", frame=frame)


# ---------------------------------------------------------------------------
# 1. SAM 3D Body + GeoCalib 推定カメラ -> 通常 Blender カメラ作成・更新
# ---------------------------------------------------------------------------

def create_or_update_camera_from_mhr(
    context: bpy.types.Context,
    rig: bpy.types.Object,
    pose_data: Dict[str, Any],
    apply_meta: Dict[str, Any],
    *,
    target_camera: Optional[bpy.types.Object] = None,
    camera_name: str = _DEFAULT_CAM_NAME,
    set_active: bool = True,
    insert_keyframes: bool = False,
    frame: Optional[int] = None,
) -> Optional[bpy.types.Object]:
    """推定されたカメラ位置・回転・画角を通常 Blender カメラとして作成／更新する。

    - キャラクターへ適用済みの重力整列回転 (R_cam_total)、身長スケール比 (scale_ratio)、
      床接地後の最終骨盤位置 (pelvis_final_arm) に完全同期してカメラを配置する。
    - sensor_fit='VERTICAL' (sensor_height=24mm) を採用するため、縦長ポートレート画像でも
      16:9 シーンでキャラの頭〜足先の縦フレーミングが元画像と一致する。
    """
    cam_meta: Dict[str, Any] = pose_data.get("camera") or {}
    pred_cam_t = cam_meta.get("pred_cam_t")
    focal_px = float(cam_meta.get("focal_length", 0.0) or 0.0)
    img_w = int(cam_meta.get("img_width", 0) or 0)
    img_h = int(cam_meta.get("img_height", 0) or 0)
    if not pred_cam_t or len(pred_cam_t) < 3 or focal_px <= 1.0 or img_h <= 0:
        return None

    M_KB: Matrix = apply_meta["M_KB"]
    R_cam_total: Matrix = apply_meta["R_cam_total"]
    scale_ratio: float = float(apply_meta["scale_ratio"])
    pelvis_final_arm: Vector = apply_meta["pelvis_final_arm"]
    mhr_root_raw_arr = (pose_data.get("posed_pos") or {}).get("root") or [0.0, 0.92, 0.0]
    mhr_root_raw = Vector((float(mhr_root_raw_arr[0]), float(mhr_root_raw_arr[1]), float(mhr_root_raw_arr[2])))

    # OpenCV カメラ座標 p_cv = F @ p_mhr + pred_cam_t (F = diag(1, -1, -1))
    # カメラ原点 (p_cv = 0) の MHR 生座標は p_mhr_cam = -F @ pred_cam_t
    p_mhr_cam = Vector((
        -float(pred_cam_t[0]),
        float(pred_cam_t[1]),
        float(pred_cam_t[2]),
    ))
    v_root_to_cam_mhr = p_mhr_cam - mhr_root_raw
    v_root_to_cam_arm = R_cam_total @ (M_KB @ v_root_to_cam_mhr) * scale_ratio

    cam_pos_arm = pelvis_final_arm + v_root_to_cam_arm
    cam_rot_arm = (R_cam_total @ M_KB).normalized()

    # アーマチュア空間 -> ワールド空間（リグの移動・回転・スケールに対応）
    rig_mw = rig.matrix_world
    cam_pos_world = rig_mw @ cam_pos_arm
    cam_rot_world = (rig_mw.to_3x3().normalized() @ cam_rot_arm).normalized()
    pelvis_world = rig_mw @ pelvis_final_arm

    cam_fwd_world = (-cam_rot_world.col[2]).normalized()
    aim_dist = max(0.5, float((pelvis_world - cam_pos_world).dot(cam_fwd_world)))

    # 既存カメラ再利用または新規作成
    cam_obj = target_camera if (target_camera is not None and target_camera.type == "CAMERA") else None
    if cam_obj is None:
        existing = bpy.data.objects.get(camera_name)
        if existing is not None and existing.type == "CAMERA" and existing.parent is None:
            cam_obj = existing
    if cam_obj is None:
        cam_data = bpy.data.cameras.new(camera_name)
        cam_obj = bpy.data.objects.new(camera_name, cam_data)
        context.scene.collection.objects.link(cam_obj)

    cam_data = cam_obj.data
    cam_data.type = "PERSP"
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_width = 36.0
    cam_data.sensor_height = 24.0
    lens_mm = max(5.0, min(500.0, cam_data.sensor_height * (focal_px / float(img_h))))
    cam_data.lens = lens_mm
    cam_data.shift_x = 0.0
    cam_data.shift_y = 0.0
    cam_data.dof.focus_distance = aim_dist

    cam_obj.matrix_world = Matrix.Translation(cam_pos_world) @ cam_rot_world.to_4x4()
    cam_obj["nakawari_aim_dist"] = float(aim_dist)
    cam_obj["nakawari_img_width"] = int(img_w)
    cam_obj["nakawari_img_height"] = int(img_h)
    cam_obj["nakawari_focal_px"] = float(focal_px)

    if set_active:
        context.scene.camera = cam_obj

    if insert_keyframes:
        fr = context.scene.frame_current if frame is None else int(frame)
        _keyframe_obj_transform(cam_obj, fr)
        cam_data.keyframe_insert(data_path="lens", frame=fr)
        cam_data.dof.keyframe_insert(data_path="focus_distance", frame=fr)

    context.view_layer.update()
    return cam_obj


# ---------------------------------------------------------------------------
# 2. Dolly Camera Rig の生成 / 検索 ＆ 通常カメラからの厳密リターゲット
# ---------------------------------------------------------------------------

def _create_fallback_dolly_rig(context: bpy.types.Context, name: str = "Dolly_Rig") -> Tuple[bpy.types.Object, bpy.types.Object]:
    """add_camera_rigs 未有効時でも互換構造の Dolly Camera Rig を構築するフォールバック。"""
    cam_data = bpy.data.cameras.new(f"{name}_Camera")
    cam_obj = bpy.data.objects.new(f"{name}_Camera", cam_data)
    context.scene.collection.objects.link(cam_obj)

    arm_data = bpy.data.armatures.new(name)
    rig_obj = bpy.data.objects.new(name, arm_data)
    context.scene.collection.objects.link(rig_obj)
    rig_obj["rig_id"] = "Dolly_Rig"

    prev_active = context.view_layer.objects.active
    prev_sel = [o for o in context.selected_objects]
    for o in prev_sel:
        o.select_set(False)
    rig_obj.select_set(True)
    context.view_layer.objects.active = rig_obj

    bpy.ops.object.mode_set(mode="EDIT")
    eb = rig_obj.data.edit_bones
    b_root = eb.new("Root")
    b_root.head = (0.0, 0.0, 0.0)
    b_root.tail = (0.0, 1.0, 0.0)

    b_aim = eb.new("Aim")
    b_aim.head = (0.0, 10.0, 1.7)
    b_aim.tail = (0.0, 11.0, 1.7)
    b_aim.parent = b_root

    b_cam = eb.new("Camera")
    b_cam.head = (0.0, 0.0, 1.7)
    b_cam.tail = (0.0, 1.0, 1.7)
    b_cam.parent = b_root

    b_off = eb.new("Camera_Offset")
    b_off.head = (0.0, 0.0, 1.7)
    b_off.tail = (0.0, 1.0, 1.7)
    b_off.parent = b_cam

    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in rig_obj.pose.bones:
        pb.rotation_mode = "XYZ"

    pb_cam = rig_obj.pose.bones["Camera"]
    pb_cam["lens"] = 50.0
    pb_cam["lens_offset"] = 0.0
    pb_cam["focus_distance"] = 10.0
    pb_cam["aperture_fstop"] = 2.8

    con = pb_cam.constraints.new("TRACK_TO")
    con.track_axis = "TRACK_Y"
    con.up_axis = "UP_Z"
    con.target = rig_obj
    con.subtarget = "Aim"
    con.use_target_z = True

    for prop_from, prop_to in (("lens", "lens"), ("focus_distance", "dof.focus_distance"), ("aperture_fstop", "dof.aperture_fstop")):
        drv = cam_obj.data.driver_add(prop_to)
        drv.driver.type = "SCRIPTED"
        var = drv.driver.variables.new()
        var.name = prop_from
        var.type = "SINGLE_PROP"
        var.targets[0].id = rig_obj
        var.targets[0].data_path = f'pose.bones["Camera"]["{prop_from}"]'
        drv.driver.expression = prop_from

    cam_obj.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
    cam_obj.location = (0.0, -1.0, 0.0)
    cam_obj.parent = rig_obj
    cam_obj.parent_type = "BONE"
    cam_obj.parent_bone = "Camera_Offset"
    cam_obj.lock_location = (True, True, True)
    cam_obj.lock_rotation = (True, True, True)
    cam_obj.lock_scale = (True, True, True)

    if prev_active is not None:
        context.view_layer.objects.active = prev_active
    return rig_obj, cam_obj


def create_dolly_camera_rig(context: bpy.types.Context) -> Tuple[bpy.types.Object, bpy.types.Object]:
    """add_camera_rigs の Dolly Camera Rig を新規生成する（未有効時はフォールバック）。"""
    prev_mode = context.mode
    if prev_mode != "OBJECT":
        try:
            bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:
            pass

    if hasattr(bpy.ops.object, "build_camera_rig"):
        saved_cursor = context.scene.cursor.location.copy()
        before_objs = set(bpy.data.objects)
        try:
            context.scene.cursor.location = Vector((0.0, 0.0, 0.0))
            bpy.ops.object.build_camera_rig(mode="DOLLY")
            rig_obj, cam_obj = resolve_dolly_rig_and_cam(context.active_object)
            if rig_obj is not None and cam_obj is not None:
                return rig_obj, cam_obj
        except Exception as exc:
            print(f"[Nakawari Poser Camera] build_camera_rig failed, using fallback: {exc}", flush=True)
            for obj in list(set(bpy.data.objects) - before_objs):
                try:
                    bpy.data.objects.remove(obj, do_unlink=True)
                except Exception:
                    pass
        finally:
            context.scene.cursor.location = saved_cursor

    return _create_fallback_dolly_rig(context)


def _compute_aim_distance(
    src_cam: bpy.types.Object,
    cam_pos: Vector,
    cam_fwd: Vector,
    target_char_rig: Optional[bpy.types.Object] = None,
) -> float:
    """通常カメラから Aim（注視点）までの自然な距離を決定する。"""
    saved_dist = float(src_cam.get("nakawari_aim_dist", 0.0) or 0.0)
    if saved_dist > 0.15:
        return saved_dist

    dof_dist = float(src_cam.data.dof.focus_distance)
    if dof_dist > 0.15 and abs(dof_dist - 10.0) > 1e-4:
        return dof_dist

    if target_char_rig is not None and target_char_rig.type == "ARMATURE":
        pb = target_char_rig.pose.bones.get("ORG-Pelvis") or target_char_rig.pose.bones.get("torso")
        if pb is not None:
            p_world = target_char_rig.matrix_world @ pb.head
            proj = float((p_world - cam_pos).dot(cam_fwd))
            if proj > 0.3:
                return proj

    return max(0.5, dof_dist if dof_dist > 0.15 else 3.0)


def _set_dolly_lens_value(
    dolly_rig: bpy.types.Object,
    dolly_cam: bpy.types.Object,
    target_lens: float,
    aim_dist: float,
) -> None:
    """Dolly Rig の lens ドライバ式（通常 / Dolly Zoom）に合わせて正確に目標焦点距離を設定する。"""
    pb_cam = dolly_rig.pose.bones.get("Camera")
    if pb_cam is None:
        dolly_cam.data.lens = target_lens
        return

    # まず標準ドライバを想定して lens を設定
    drv_expr = "lens"
    ad = dolly_cam.data.animation_data
    if ad is not None:
        for fc in ad.drivers:
            if fc.data_path == "lens":
                drv_expr = (fc.driver.expression or "lens").strip()
                break

    if drv_expr == "lens":
        pb_cam["lens"] = float(target_lens)
        if "lens_offset" in pb_cam:
            pb_cam["lens_offset"] = 0.0
    else:
        # Dolly Zoom が有効な場合は標準 "lens" に戻すか、現在距離から逆算
        if ad is not None:
            for fc in ad.drivers:
                if fc.data_path == "lens":
                    fc.driver.expression = "lens"
        pb_cam["lens"] = float(target_lens)
        if "lens_offset" in pb_cam:
            pb_cam["lens_offset"] = 0.0


def _retarget_single_frame_to_dolly(
    context: bpy.types.Context,
    src_cam: bpy.types.Object,
    dolly_rig: bpy.types.Object,
    dolly_cam: bpy.types.Object,
    *,
    target_char_rig: Optional[bpy.types.Object] = None,
    insert_keyframes: bool = False,
    frame: Optional[int] = None,
) -> None:
    """現在フレームの src_cam の位置・回転・画角・シフト・DOF を Dolly Camera Rig へ完全転写する。"""
    context.view_layer.update()
    src_mat = src_cam.matrix_world.copy()
    cam_pos = src_mat.to_translation()
    cam_rot_world = src_mat.to_3x3().normalized()
    cam_fwd = (-cam_rot_world.col[2]).normalized()

    aim_dist = _compute_aim_distance(src_cam, cam_pos, cam_fwd, target_char_rig=target_char_rig)
    aim_pos = cam_pos + cam_fwd * aim_dist

    # 光学パラメータ（画角計算の前提となる sensor_fit / sensor_width / sensor_height / shift）を同期
    src_d = src_cam.data
    dst_d = dolly_cam.data
    dst_d.type = src_d.type
    dst_d.sensor_fit = src_d.sensor_fit
    dst_d.sensor_width = src_d.sensor_width
    dst_d.sensor_height = src_d.sensor_height
    dst_d.shift_x = src_d.shift_x
    dst_d.shift_y = src_d.shift_y
    dst_d.clip_start = src_d.clip_start
    dst_d.clip_end = src_d.clip_end
    if src_d.type == "ORTHO":
        dst_d.ortho_scale = src_d.ortho_scale

    pbones = dolly_rig.pose.bones
    pb_cam = pbones["Camera"]
    pb_aim = pbones["Aim"]
    pb_off = pbones["Camera_Offset"]

    # 1. Camera_Offset と Aim 回転を初期化し、Aim と Camera の位置を正確に配置
    pb_off.location = Vector((0.0, 0.0, 0.0))
    _zero_pbone_rotation(pb_off)
    _zero_pbone_rotation(pb_aim)
    _zero_pbone_rotation(pb_cam)
    dolly_rig.update_tag()
    context.view_layer.update()

    _set_pbone_world_pos(context, dolly_rig, pb_aim, aim_pos)
    _set_pbone_world_pos(context, dolly_rig, pb_cam, cam_pos)
    dolly_rig.update_tag()
    context.view_layer.update()

    # 2. TRACK_TO 適用後の Camera に対して、ロール角（および天頂付近の回転差）を Camera_Offset で 0 誤差補正
    #    Dolly_Camera は Camera_Offset の子で local Rx(+90°) 回転されているため、
    #    Camera_Offset の目標ワールド回転 = src_cam_rot_world @ Rx(-90°)
    rx_neg90 = Matrix.Rotation(-math.pi / 2.0, 3, "X")
    desired_off_rot_world = (cam_rot_world @ rx_neg90).normalized()
    rig_rot_world = dolly_rig.matrix_world.to_3x3().normalized()
    desired_off_rot_arm = (rig_rot_world.transposed() @ desired_off_rot_world).normalized()
    cam_pos_arm = dolly_rig.matrix_world.inverted() @ cam_pos
    target_off_arm = Matrix.Translation(cam_pos_arm) @ desired_off_rot_arm.to_4x4()

    local_off = dolly_rig.convert_space(
        pose_bone=pb_off,
        matrix=target_off_arm,
        from_space="POSE",
        to_space="LOCAL",
    )
    pb_off.location = Vector((0.0, 0.0, 0.0))
    _set_pbone_rotation_local(pb_off, local_off.to_3x3().normalized())

    # 3. 焦点距離 & DOF 距離をカスタムプロパティへ反映
    _set_dolly_lens_value(dolly_rig, dolly_cam, float(src_d.lens), aim_dist)
    if "focus_distance" in pb_cam:
        pb_cam["focus_distance"] = float(aim_dist)
    if "aperture_fstop" in pb_cam:
        pb_cam["aperture_fstop"] = float(src_d.dof.aperture_fstop)
    dst_d.dof.use_dof = src_d.dof.use_dof

    dolly_rig.update_tag()
    context.view_layer.update()

    if insert_keyframes:
        fr = context.scene.frame_current if frame is None else int(frame)
        pb_cam.keyframe_insert(data_path="location", frame=fr)
        if "lens" in pb_cam:
            pb_cam.keyframe_insert(data_path='["lens"]', frame=fr)
        if "focus_distance" in pb_cam:
            pb_cam.keyframe_insert(data_path='["focus_distance"]', frame=fr)
        pb_aim.keyframe_insert(data_path="location", frame=fr)
        _keyframe_pbone_rot(pb_off, fr)


def _collect_camera_key_frames(cam_obj: bpy.types.Object) -> List[int]:
    frames = set()
    for id_block in (cam_obj, cam_obj.data):
        ad = getattr(id_block, "animation_data", None)
        act = ad.action if ad else None
        if act is None:
            continue
        for fc in act.fcurves:
            for kp in fc.keyframe_points:
                frames.add(int(round(kp.co.x)))
    return sorted(frames)


def retarget_camera_to_dolly_rig(
    context: bpy.types.Context,
    src_cam: bpy.types.Object,
    *,
    dolly_rig_obj: Optional[bpy.types.Object] = None,
    target_char_rig: Optional[bpy.types.Object] = None,
    allow_create: bool = False,
    bake_keyframes: bool = True,
    insert_keyframes: bool = True,
    set_active: bool = True,
) -> Tuple[bpy.types.Object, bpy.types.Object, int]:
    """通常カメラ (src_cam) を指定された Dolly Camera Rig へ同じ位置・向き・画角でリターゲットする。

    - allow_create=False（既定）のとき、dolly_rig_obj 未指定では新規作成せずエラーにする。
    - src_cam に複数フレームのキーがあるかつ bake_keyframes=True の場合、全キーフレームを自動転写する。
    """
    if src_cam is None or src_cam.type != "CAMERA":
        raise ValueError("変換元の通常カメラを指定してください。")

    dolly_rig, dolly_cam = resolve_dolly_rig_and_cam(dolly_rig_obj)
    if dolly_rig is None or dolly_cam is None:
        if allow_create:
            dolly_rig, dolly_cam = create_dolly_camera_rig(context)
        else:
            raise ValueError("変換先の Dolly Camera Rig を選択してください。")

    if dolly_cam == src_cam:
        raise ValueError("変換元と変換先が同じカメラです。別の変換先 Dolly Rig を選択してください。")

    scene = context.scene
    saved_frame = scene.frame_current
    key_frames = _collect_camera_key_frames(src_cam) if bake_keyframes else []

    frames_processed = 0
    try:
        if len(key_frames) >= 2:
            for fr in key_frames:
                scene.frame_set(fr)
                _retarget_single_frame_to_dolly(
                    context,
                    src_cam,
                    dolly_rig,
                    dolly_cam,
                    target_char_rig=target_char_rig,
                    insert_keyframes=True,
                    frame=fr,
                )
                frames_processed += 1
        else:
            _retarget_single_frame_to_dolly(
                context,
                src_cam,
                dolly_rig,
                dolly_cam,
                target_char_rig=target_char_rig,
                insert_keyframes=insert_keyframes,
                frame=saved_frame,
            )
            frames_processed = 1
    finally:
        scene.frame_set(saved_frame)
        dolly_rig.update_tag()
        context.view_layer.update()

    if set_active:
        scene.camera = dolly_cam

    return dolly_rig, dolly_cam, frames_processed
