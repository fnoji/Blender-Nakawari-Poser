# -*- coding: utf-8 -*-
"""Nakawari Poser — Rigify (RIG-*) 専用リターゲット・IKスナップ・床接地・範囲限定ベイク。"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

# ---------------------------------------------------------------------------
# SOMA 30 関節定義 (Kimodo SOMASkeleton30 と完全一致)
# ---------------------------------------------------------------------------

SOMA_JOINT_ORDER: List[str] = [
    "Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head",
    "Jaw", "LeftEye", "RightEye",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "LeftHandThumbEnd", "LeftHandMiddleEnd",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand", "RightHandThumbEnd", "RightHandMiddleEnd",
    "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase",
    "RightLeg", "RightShin", "RightFoot", "RightToeBase",
]

SOMA_JOINT_PARENTS: List[int] = [
    -1, 0, 1, 2, 3, 4, 5, 6, 6, 6,
    3, 10, 11, 12, 13, 13,
    3, 16, 17, 18, 19, 19,
    0, 22, 23, 24,
    0, 26, 27, 28,
]

SOMA_DEFAULT_REST_DIRS_YUP: Dict[str, Tuple[float, float, float]] = {
    "Hips": (0.0, 1.0, 0.0), "Spine1": (0.0, 1.0, 0.0), "Spine2": (0.0, 1.0, 0.0),
    "Chest": (0.0, 1.0, 0.0), "Neck1": (0.0, 1.0, 0.0), "Neck2": (0.0, 1.0, 0.0), "Head": (0.0, 1.0, 0.0),
    "LeftShoulder": (1.0, 0.0, 0.0), "LeftArm": (1.0, 0.0, 0.0), "LeftForeArm": (1.0, 0.0, 0.0), "LeftHand": (1.0, 0.0, 0.0),
    "RightShoulder": (-1.0, 0.0, 0.0), "RightArm": (-1.0, 0.0, 0.0), "RightForeArm": (-1.0, 0.0, 0.0), "RightHand": (-1.0, 0.0, 0.0),
    "LeftLeg": (0.0, -1.0, 0.0), "LeftShin": (0.0, -1.0, 0.0), "LeftFoot": (0.0, -0.35, 0.937), "LeftToeBase": (0.0, 0.0, 1.0),
    "RightLeg": (0.0, -1.0, 0.0), "RightShin": (0.0, -1.0, 0.0), "RightFoot": (0.0, -0.35, 0.937), "RightToeBase": (0.0, 0.0, 1.0),
}

SOMA_TO_ORG_BONE: Dict[str, Tuple[str, ...]] = {
    "Hips": ("ORG-Pelvis", "ORG-spine"),
    "Spine1": ("ORG-Spine", "ORG-spine.001"),
    "Spine2": ("ORG-Spine1", "ORG-spine.002"),
    "Chest": ("ORG-Spine2", "ORG-spine.003"),
    "Neck1": ("ORG-neck", "ORG-spine.004"),
    "Neck2": ("ORG-neck", "ORG-spine.005"),
    "Head": ("ORG-head", "ORG-spine.006"),
    "LeftShoulder": ("ORG-shoulder.L",), "LeftArm": ("ORG-upper_arm.L",),
    "LeftForeArm": ("ORG-forearm.L",), "LeftHand": ("ORG-hand.L",),
    "RightShoulder": ("ORG-shoulder.R",), "RightArm": ("ORG-upper_arm.R",),
    "RightForeArm": ("ORG-forearm.R",), "RightHand": ("ORG-hand.R",),
    "LeftLeg": ("ORG-thigh.L",), "LeftShin": ("ORG-shin.L",),
    "LeftFoot": ("ORG-foot.L",), "LeftToeBase": ("ORG-toe_ik.L", "ORG-toe.L"),
    "RightLeg": ("ORG-thigh.R",), "RightShin": ("ORG-shin.R",),
    "RightFoot": ("ORG-foot.R",), "RightToeBase": ("ORG-toe_ik.R", "ORG-toe.R"),
}

BODY_TORSO_BONES: Tuple[str, ...] = ("torso", "hips", "chest", "neck", "head", "shoulder.L", "shoulder.R")
ARM_FK_BONES: Tuple[str, ...] = ("upper_arm_fk.L", "forearm_fk.L", "hand_fk.L", "upper_arm_fk.R", "forearm_fk.R", "hand_fk.R")
ARM_IK_BONES: Tuple[str, ...] = ("hand_ik.L", "upper_arm_ik_target.L", "hand_ik.R", "upper_arm_ik_target.R")
LEG_FK_BONES: Tuple[str, ...] = ("thigh_fk.L", "shin_fk.L", "foot_fk.L", "toe_fk.L", "thigh_fk.R", "shin_fk.R", "foot_fk.R", "toe_fk.R")
LEG_IK_BONES: Tuple[str, ...] = ("foot_ik.L", "toe_ik.L", "thigh_ik_target.L", "foot_ik.R", "toe_ik.R", "thigh_ik_target.R")
BODY_CONTROL_BONES: Tuple[str, ...] = BODY_TORSO_BONES + ARM_FK_BONES + ARM_IK_BONES + LEG_FK_BONES + LEG_IK_BONES
FINGER_CONTROL_PREFIXES: Tuple[str, ...] = ("thumb.", "f_index.", "f_middle.", "f_ring.", "f_pinky.")

MHR_FINGER_SPECS: List[Tuple[str, str, str]] = [
    ("l_thumb1", "l_thumb2", "thumb.01.L"), ("l_thumb2", "l_thumb3", "thumb.02.L"), ("l_thumb3", "l_thumb_null", "thumb.03.L"),
    ("l_index1", "l_index2", "f_index.01.L"), ("l_index2", "l_index3", "f_index.02.L"), ("l_index3", "l_index_null", "f_index.03.L"),
    ("l_middle1", "l_middle2", "f_middle.01.L"), ("l_middle2", "l_middle3", "f_middle.02.L"), ("l_middle3", "l_middle_null", "f_middle.03.L"),
    ("l_ring1", "l_ring2", "f_ring.01.L"), ("l_ring2", "l_ring3", "f_ring.02.L"), ("l_ring3", "l_ring_null", "f_ring.03.L"),
    ("l_pinky1", "l_pinky2", "f_pinky.01.L"), ("l_pinky2", "l_pinky3", "f_pinky.02.L"), ("l_pinky3", "l_pinky_null", "f_pinky.03.L"),
    ("r_thumb1", "r_thumb2", "thumb.01.R"), ("r_thumb2", "r_thumb3", "thumb.02.R"), ("r_thumb3", "r_thumb_null", "thumb.03.R"),
    ("r_index1", "r_index2", "f_index.01.R"), ("r_index2", "r_index3", "f_index.02.R"), ("r_index3", "r_index_null", "f_index.03.R"),
    ("r_middle1", "r_middle2", "f_middle.01.R"), ("r_middle2", "r_middle3", "f_middle.02.R"), ("r_middle3", "r_middle_null", "f_middle.03.R"),
    ("r_ring1", "r_ring2", "f_ring.01.R"), ("r_ring2", "r_ring3", "f_ring.02.R"), ("r_ring3", "r_ring_null", "f_ring.03.R"),
    ("r_pinky1", "r_pinky2", "f_pinky.01.R"), ("r_pinky2", "r_pinky3", "f_pinky.02.R"), ("r_pinky3", "r_pinky_null", "f_pinky.03.R"),
]


# ---------------------------------------------------------------------------
# 座標変換・数学ユーティリティ
# ---------------------------------------------------------------------------

def _detect_basis_kb(rig: bpy.types.Object) -> Matrix:
    """Y-up (+X=左, +Y=上, +Z=前) -> Blender Rigify アーマチュア空間への 3x3 基底変換行列。"""
    bones = rig.data.bones
    fwd = Vector((0.0, -1.0, 0.0))
    foot_l = bones.get("ORG-foot.L") or bones.get("foot_fk.L")
    toe_l = bones.get("ORG-toe_ik.L") or bones.get("ORG-toe.L") or bones.get("toe_fk.L")
    if foot_l and toe_l:
        v = toe_l.head_local - foot_l.head_local
        v.z = 0.0
        if v.length > 1e-4:
            fwd = v.normalized()
    if fwd.y > 0.0:
        return Matrix(((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)))
    return Matrix(((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)))


def _pick_bone(rig: bpy.types.Object, candidates: Sequence[str]) -> Optional[bpy.types.Bone]:
    for c in candidates:
        b = rig.data.bones.get(c)
        if b is not None:
            return b
    return None


def _bone_rest_dir(bone: bpy.types.Bone, child_bone: Optional[bpy.types.Bone] = None) -> Vector:
    if child_bone is not None:
        v = child_bone.head_local - bone.head_local
        if v.length > 1e-5:
            return v.normalized()
    v = bone.tail_local - bone.head_local
    return v.normalized() if v.length > 1e-5 else Vector((0.0, 0.0, 1.0))


def _align_rot(u_from: Vector, u_to: Vector) -> Matrix:
    a = u_from.normalized() if u_from.length > 1e-6 else Vector((0.0, 0.0, 1.0))
    b = u_to.normalized() if u_to.length > 1e-6 else Vector((0.0, 0.0, 1.0))
    return a.rotation_difference(b).to_matrix()


def _frame_from_two_axes(primary: Vector, secondary: Vector) -> Matrix:
    y = primary.normalized()
    x = secondary - y * secondary.dot(y)
    if x.length < 1e-5:
        fallback = Vector((0.0, 0.0, 1.0)) if abs(y.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        x = fallback.cross(y)
    x.normalize()
    z = x.cross(y).normalized()
    x = y.cross(z).normalized()
    return Matrix(((x.x, y.x, z.x), (x.y, y.y, z.y), (x.z, y.z, z.z)))


def _set_pbone_rotation_basis(pb: bpy.types.PoseBone, rot3: Matrix) -> None:
    if pb.rotation_mode == "QUATERNION":
        pb.rotation_quaternion = rot3.to_quaternion().normalized()
    elif pb.rotation_mode == "AXIS_ANGLE":
        ax, ang = rot3.to_quaternion().normalized().to_axis_angle()
        pb.rotation_axis_angle = (ang, ax.x, ax.y, ax.z)
    else:
        pb.rotation_euler = rot3.to_euler(pb.rotation_mode)


def _zero_pbone_rotation(pb: bpy.types.PoseBone) -> None:
    if pb.rotation_mode == "QUATERNION":
        pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
    elif pb.rotation_mode == "AXIS_ANGLE":
        pb.rotation_axis_angle = (0.0, 0.0, 1.0, 0.0)
    else:
        pb.rotation_euler = (0.0, 0.0, 0.0)


def _get_pbone_base_matrix(pb: bpy.types.PoseBone) -> Matrix:
    """pb.matrix = base_mat @ pb.matrix_basis となる base_mat（親＋レスト）を返す。"""
    return pb.matrix @ pb.matrix_basis.inverted()


def _apply_armature_delta_to_pbone(
    context: bpy.types.Context,
    pb: Optional[bpy.types.PoseBone],
    delta_arm: Matrix,
    *,
    set_location_arm: Optional[Vector] = None,
) -> None:
    if pb is None:
        return
    _zero_pbone_rotation(pb)
    if set_location_arm is not None:
        pb.location = Vector((0.0, 0.0, 0.0))
    context.view_layer.update()

    base_mat = pb.matrix.copy()
    base_rot = base_mat.to_3x3().normalized()
    desired_rot = delta_arm @ pb.bone.matrix_local.to_3x3().normalized()
    basis_rot = base_rot.transposed() @ desired_rot
    _set_pbone_rotation_basis(pb, basis_rot)

    if set_location_arm is not None:
        delta_pos = set_location_arm - base_mat.to_translation()
        pb.location = base_mat.to_3x3().inverted_safe() @ delta_pos


def _set_pbone_target_arm_matrix(
    context: bpy.types.Context,
    pb: Optional[bpy.types.PoseBone],
    target_arm_mat: Matrix,
    *,
    apply_rotation: bool = True,
    apply_location: bool = True,
) -> None:
    """pb 自身の回転や use_local_location 設定に左右されず、厳密に pb.matrix を target_arm_mat へ合わせる。"""
    if pb is None or (not apply_location and not apply_rotation):
        return
    context.view_layer.update()
    arm_obj = pb.id_data
    cur_mat = pb.matrix.copy()

    if apply_location and apply_rotation:
        desired = target_arm_mat
    elif apply_location:
        desired = Matrix.Translation(target_arm_mat.to_translation()) @ cur_mat.to_3x3().to_4x4()
    else:
        desired = Matrix.Translation(cur_mat.to_translation()) @ target_arm_mat.to_3x3().to_4x4()

    local_mat = arm_obj.convert_space(
        pose_bone=pb,
        matrix=desired,
        from_space="POSE",
        to_space="LOCAL",
    )
    if apply_location:
        pb.location = local_mat.to_translation()
    if apply_rotation:
        _set_pbone_rotation_basis(pb, local_mat.to_3x3().normalized())


def _translate_pbone_arm(context: bpy.types.Context, pb: Optional[bpy.types.PoseBone], delta_arm: Vector) -> None:
    """pb をアーマチュア空間で delta_arm だけ厳密に平行移動する（自身の回転に依存しない）。"""
    if pb is None or delta_arm.length < 1e-8:
        return
    context.view_layer.update()
    cur_pos = pb.matrix.to_translation()
    _set_pbone_target_arm_matrix(
        context, pb, Matrix.Translation(cur_pos + delta_arm), apply_rotation=False, apply_location=True
    )


def _rot3_to_axis_angle_list(m: Matrix) -> List[float]:
    q = m.to_quaternion().normalized()
    angle = 2.0 * math.acos(max(-1.0, min(1.0, q.w)))
    s = math.sqrt(max(0.0, 1.0 - q.w * q.w))
    if s < 1e-6:
        return [0.0, 0.0, 0.0]
    return [float(q.x / s * angle), float(q.y / s * angle), float(q.z / s * angle)]


def _align_pbone_rot_to_prev_key(pb: bpy.types.PoseBone, frame: int) -> None:
    """直前の既存キーフレームに対してクォータニオン符号反転・オイラー360°飛びを防ぐよう pb の回転表現を揃える。"""
    arm_obj = pb.id_data
    ad = getattr(arm_obj, "animation_data", None)
    act = ad.action if ad is not None else None
    if act is None:
        return

    if pb.rotation_mode == "QUATERNION":
        dp = f'pose.bones["{pb.name}"].rotation_quaternion'
        fcs = [act.fcurves.find(dp, index=i) for i in range(4)]
        if not all(fcs):
            return
        prev_frames = [
            kp.co.x for kp in fcs[0].keyframe_points if kp.co.x < frame - 0.05
        ]
        if not prev_frames:
            return
        prev_fr = max(prev_frames)
        prev_q = Quaternion((
            fcs[0].evaluate(prev_fr),
            fcs[1].evaluate(prev_fr),
            fcs[2].evaluate(prev_fr),
            fcs[3].evaluate(prev_fr),
        ))
        cur_q = pb.rotation_quaternion.normalized()
        if prev_q.magnitude > 1e-6 and prev_q.dot(cur_q) < 0.0:
            pb.rotation_quaternion = -cur_q
    elif pb.rotation_mode != "AXIS_ANGLE":
        dp = f'pose.bones["{pb.name}"].rotation_euler'
        fcs = [act.fcurves.find(dp, index=i) for i in range(3)]
        if not all(fcs):
            return
        prev_frames = [
            kp.co.x for kp in fcs[0].keyframe_points if kp.co.x < frame - 0.05
        ]
        if not prev_frames:
            return
        prev_fr = max(prev_frames)
        prev_e = pb.rotation_euler.copy()
        prev_e.x = fcs[0].evaluate(prev_fr)
        prev_e.y = fcs[1].evaluate(prev_fr)
        prev_e.z = fcs[2].evaluate(prev_fr)
        cur_e = pb.rotation_euler.copy()
        cur_e.make_compatible(prev_e)
        pb.rotation_euler = cur_e


def _ensure_action_rot_continuity(
    rig: bpy.types.Object,
    bone_names: Sequence[str],
    start_frame: int,
    end_frame: int,
) -> None:
    """[start_frame, end_frame] および end_frame 以降の境界を含めてクォータニオン符号・オイラー連続性を保証する。

    360° 回転などで end_frame の既存キーと逆符号になった場合は、end_frame 以降の全キー
    (およびハンドル) を一括反転することで、ポーズと後続アニメーションを完全不変のままフリップを解消する。
    """
    ad = rig.animation_data
    act = ad.action if ad is not None else None
    if act is None:
        return

    for bn in bone_names:
        # 1) Quaternion F-Curves (4チャンネル同時走査)
        dp_q = f'pose.bones["{bn}"].rotation_quaternion'
        fcs_q = [act.fcurves.find(dp_q, index=i) for i in range(4)]
        if all(fcs_q):
            n_kps = len(fcs_q[0].keyframe_points)
            if n_kps >= 2 and all(len(fc.keyframe_points) == n_kps for fc in fcs_q):
                # start_frame 直前のキーから順に走査し、end_frame 境界での反転は後続全キーへ伝播
                flipped_tail = False
                prev_q: Optional[Quaternion] = None
                changed = False
                for idx in range(n_kps):
                    fr = float(fcs_q[0].keyframe_points[idx].co.x)
                    if fr < start_frame - 0.5:
                        prev_q = Quaternion(tuple(fc.keyframe_points[idx].co.y for fc in fcs_q))
                        continue

                    if flipped_tail:
                        for fc in fcs_q:
                            kp = fc.keyframe_points[idx]
                            kp.co.y = -kp.co.y
                            kp.handle_left.y = -kp.handle_left.y
                            kp.handle_right.y = -kp.handle_right.y
                        changed = True
                        prev_q = Quaternion(tuple(fc.keyframe_points[idx].co.y for fc in fcs_q))
                        continue

                    cur_q = Quaternion(tuple(fc.keyframe_points[idx].co.y for fc in fcs_q))
                    if prev_q is not None and prev_q.magnitude > 1e-6 and cur_q.magnitude > 1e-6:
                        if prev_q.dot(cur_q) < 0.0:
                            for fc in fcs_q:
                                kp = fc.keyframe_points[idx]
                                kp.co.y = -kp.co.y
                                kp.handle_left.y = -kp.handle_left.y
                                kp.handle_right.y = -kp.handle_right.y
                            cur_q = -cur_q
                            changed = True
                            if fr >= end_frame - 0.5:
                                flipped_tail = True
                    prev_q = cur_q
                if changed:
                    for fc in fcs_q:
                        fc.update()

        # 2) Euler F-Curves (180°/-180° ラップアラウンド解消)
        dp_e = f'pose.bones["{bn}"].rotation_euler'
        fcs_e = [act.fcurves.find(dp_e, index=i) for i in range(3)]
        if all(fcs_e):
            n_kps = len(fcs_e[0].keyframe_points)
            if n_kps >= 2 and all(len(fc.keyframe_points) == n_kps for fc in fcs_e):
                pb = rig.pose.bones.get(bn)
                order = pb.rotation_mode if (pb is not None and pb.rotation_mode not in ("QUATERNION", "AXIS_ANGLE")) else "XYZ"
                prev_e = None
                changed_e = False
                for idx in range(n_kps):
                    fr = float(fcs_e[0].keyframe_points[idx].co.x)
                    cur_e = pb.rotation_euler.copy() if (pb is not None and pb.rotation_mode == order) else Vector((0, 0, 0)).to_track_quat("Z", "Y").to_euler(order)
                    cur_e.x = fcs_e[0].keyframe_points[idx].co.y
                    cur_e.y = fcs_e[1].keyframe_points[idx].co.y
                    cur_e.z = fcs_e[2].keyframe_points[idx].co.y
                    if fr < start_frame - 0.5:
                        prev_e = cur_e
                        continue
                    if prev_e is not None:
                        compat = cur_e.copy()
                        compat.make_compatible(prev_e)
                        shifts = (compat.x - cur_e.x, compat.y - cur_e.y, compat.z - cur_e.z)
                        if any(abs(s) > 1e-4 for s in shifts):
                            for ci, fc in enumerate(fcs_e):
                                kp = fc.keyframe_points[idx]
                                kp.co.y += shifts[ci]
                                kp.handle_left.y += shifts[ci]
                                kp.handle_right.y += shifts[ci]
                            changed_e = True
                        cur_e = compat
                    prev_e = cur_e
                if changed_e:
                    for fc in fcs_e:
                        fc.update()


def _keyframe_pbone(pb: Optional[bpy.types.PoseBone], frame: int, *, loc: bool = False, rot: bool = True) -> None:
    if pb is None:
        return
    grp = pb.name
    if loc:
        pb.keyframe_insert(data_path="location", frame=frame, group=grp)
    if rot:
        _align_pbone_rot_to_prev_key(pb, frame)
        if pb.rotation_mode == "QUATERNION":
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame, group=grp)
        elif pb.rotation_mode == "AXIS_ANGLE":
            pb.keyframe_insert(data_path="rotation_axis_angle", frame=frame, group=grp)
        else:
            pb.keyframe_insert(data_path="rotation_euler", frame=frame, group=grp)


def _assign_fcurves_to_bone_groups(
    action: Optional[bpy.types.Action], bone_names: Sequence[str]
) -> None:
    """対象ボーンの F-Curve でグループ未割り当て (Object Transforms 扱い) のものを各ボーン名グループへ格納する。"""
    if action is None:
        return
    target_set = set(bone_names)
    for fc in action.fcurves:
        if fc.group is not None:
            continue
        dp = fc.data_path
        if not dp.startswith('pose.bones["'):
            continue
        bname = dp.split('"')[1]
        if bname in target_set:
            grp = action.groups.get(bname) or action.groups.new(bname)
            fc.group = grp


def _has_bone_key_at_or_after(
    action: Optional[bpy.types.Action], bone_name: str, min_frame: float, *, ignore_generated: bool = False
) -> bool:
    """min_frame 以上に指定ボーンのキーが存在するか判定する。"""
    if action is None:
        return False
    prefix = f'pose.bones["{bone_name}"].'
    for fc in action.fcurves:
        if not fc.data_path.startswith(prefix):
            continue
        for kp in fc.keyframe_points:
            if ignore_generated and kp.type == "GENERATED":
                continue
            if kp.co.x >= min_frame - 0.1:
                return True
    return False


def _has_bone_key_at_or_before(
    action: Optional[bpy.types.Action], bone_name: str, max_frame: float, *, ignore_generated: bool = False
) -> bool:
    """max_frame 以下に指定ボーンのキーが存在するか判定する。"""
    if action is None:
        return False
    prefix = f'pose.bones["{bone_name}"].'
    for fc in action.fcurves:
        if not fc.data_path.startswith(prefix):
            continue
        for kp in fc.keyframe_points:
            if ignore_generated and kp.type == "GENERATED":
                continue
            if kp.co.x <= max_frame + 0.1:
                return True
    return False


def _capture_pbone_local_pose(pb: bpy.types.PoseBone) -> Tuple[Vector, str, object]:
    """ポーズボーンの現在ローカル Transform (location, rotation_mode, rot_copy) を取得する。"""
    rmode = pb.rotation_mode
    if rmode == "QUATERNION":
        rot_val = pb.rotation_quaternion.copy()
    elif rmode == "AXIS_ANGLE":
        rot_val = list(pb.rotation_axis_angle)
    else:
        rot_val = pb.rotation_euler.copy()
    return (pb.location.copy(), rmode, rot_val)


def _restore_pbone_local_pose(pb: bpy.types.PoseBone, pose_data: Tuple[Vector, str, object]) -> None:
    """_capture_pbone_local_pose で保存したローカル Transform をポーズボーンへ復元する。"""
    loc, rmode, rot_val = pose_data
    pb.location = loc.copy()
    if pb.rotation_mode == rmode:
        if rmode == "QUATERNION":
            pb.rotation_quaternion = rot_val.copy()  # type: ignore[union-attr]
        elif rmode == "AXIS_ANGLE":
            pb.rotation_axis_angle = rot_val  # type: ignore[assignment]
        else:
            pb.rotation_euler = rot_val.copy()  # type: ignore[union-attr]
    else:
        if rmode == "QUATERNION":
            q = rot_val.normalized()  # type: ignore[union-attr]
        elif rmode == "AXIS_ANGLE":
            q = Quaternion(Vector((rot_val[1], rot_val[2], rot_val[3])), rot_val[0]).normalized()  # type: ignore[index]
        else:
            q = rot_val.to_quaternion().normalized()  # type: ignore[union-attr]
        _set_pbone_rotation_basis(pb, q.to_matrix())


def _blend_pbone_to_pose(pb: bpy.types.PoseBone, target_pose: Tuple[Vector, str, object], weight_to_target: float) -> None:
    """現在の pb ローカル姿勢と target_pose を weight_to_target (0=現在, 1=目標) で SLERP/LERP ブレンドする。"""
    w = max(0.0, min(1.0, float(weight_to_target)))
    if w <= 1e-6:
        return
    if w >= 1.0 - 1e-6:
        _restore_pbone_local_pose(pb, target_pose)
        return

    tgt_loc, tgt_rmode, tgt_rot = target_pose
    pb.location = pb.location.lerp(tgt_loc, w)

    if tgt_rmode == "QUATERNION":
        q_tgt = tgt_rot.normalized()  # type: ignore[union-attr]
    elif tgt_rmode == "AXIS_ANGLE":
        q_tgt = Quaternion(Vector((tgt_rot[1], tgt_rot[2], tgt_rot[3])), tgt_rot[0]).normalized()  # type: ignore[index]
    else:
        q_tgt = tgt_rot.to_quaternion().normalized()  # type: ignore[union-attr]

    if pb.rotation_mode == "QUATERNION":
        q_cur = pb.rotation_quaternion.normalized()
        if q_cur.dot(q_tgt) < 0.0:
            q_tgt = -q_tgt
        pb.rotation_quaternion = q_cur.slerp(q_tgt, w)
    elif pb.rotation_mode == "AXIS_ANGLE":
        aa = pb.rotation_axis_angle
        q_cur = Quaternion(Vector((aa[1], aa[2], aa[3])), aa[0]).normalized()
        if q_cur.dot(q_tgt) < 0.0:
            q_tgt = -q_tgt
        q_blend = q_cur.slerp(q_tgt, w)
        ax, ang = q_blend.to_axis_angle()
        pb.rotation_axis_angle = (ang, ax.x, ax.y, ax.z)
    else:
        cur_e = pb.rotation_euler.copy()
        q_cur = cur_e.to_quaternion().normalized()
        if q_cur.dot(q_tgt) < 0.0:
            q_tgt = -q_tgt
        q_blend = q_cur.slerp(q_tgt, w)
        e_blend = q_blend.to_euler(pb.rotation_mode)
        e_blend.make_compatible(cur_e)
        pb.rotation_euler = e_blend


def _apply_chest_compensated(
    context: bpy.types.Context,
    rig: bpy.types.Object,
    chest_pb: Optional[bpy.types.PoseBone],
    d_chest: Matrix,
) -> None:
    """tweak_Spine* のホールド残留や influence<1.0 を吸収し、ORG-Chest が目標デルタ d_chest になるよう chest を補正適用する。"""
    if chest_pb is None:
        return
    _apply_armature_delta_to_pbone(context, chest_pb, d_chest)
    org_b = _pick_bone(rig, SOMA_TO_ORG_BONE.get("Chest", ()))
    org_pb = rig.pose.bones.get(org_b.name) if org_b is not None else None
    if org_pb is None:
        return

    rest_org_inv = org_pb.bone.matrix_local.to_3x3().normalized().transposed()
    rest_chest_inv = chest_pb.bone.matrix_local.to_3x3().normalized().transposed()
    best_d_apply = d_chest.copy()
    best_err_ang = float("inf")

    d_apply = d_chest.copy()
    for it in range(6):
        context.view_layer.update()
        cur_org_d = org_pb.matrix.to_3x3().normalized() @ rest_org_inv
        err = d_chest @ cur_org_d.transposed()
        err_q = err.to_quaternion().normalized()
        err_ang = err_q.angle
        if err_ang < best_err_ang:
            best_err_ang = err_ang
            best_d_apply = d_apply.copy()
        elif it > 0 and err_ang > best_err_ang + 1e-3:
            # 発散を検知した場合は最良状態へ戻して打ち切る
            _apply_armature_delta_to_pbone(context, chest_pb, best_d_apply)
            return
        if err_ang < 0.002:
            return
        cur_chest_d = chest_pb.matrix.to_3x3().normalized() @ rest_chest_inv
        d_apply = (err @ cur_chest_d).to_3x3()
        _apply_armature_delta_to_pbone(context, chest_pb, d_apply)


def _smootherstep(t: float) -> float:
    x = max(0.0, min(1.0, float(t)))
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def _feather_and_smooth_scalar_fc(
    fc: bpy.types.FCurve,
    b_frame: float,
    side: str,
    win_lo: float,
    win_hi: float,
    smooth_width: int,
) -> None:
    """単一 F-Curve (location / euler 各チャンネル) の境界段差を速度連続フェザリング＋2パス平滑で馴染ませる。"""
    n_kps = len(fc.keyframe_points)
    if n_kps < 3:
        return
    idxs = [i for i in range(n_kps) if (win_lo - 0.1) <= fc.keyframe_points[i].co.x <= (win_hi + 0.1)]
    m = len(idxs)
    if m < 3:
        return

    frames = [float(fc.keyframe_points[i].co.x) for i in idxs]
    vals = [float(fc.keyframe_points[i].co.y) for i in idxs]
    span = max(1e-4, frames[-1] - frames[0])

    # 1) 外挿ベースの境界フェザリング (端点は不動で、予測ズレを smootherstep で内点へ配分)
    if m >= 4:
        if side == "RIGHT":
            dt_prev = max(1e-4, frames[-2] - frames[-3])
            dt_last = max(1e-4, frames[-1] - frames[-2])
            vel = max(-0.25, min(0.25, (vals[-2] - vals[-3]) / dt_prev))
            ex = vals[-2] + vel * dt_last
            err = vals[-1] - ex
            for k in range(1, m - 1):
                if fc.keyframe_points[idxs[k]].type != "GENERATED":
                    continue
                vals[k] += err * _smootherstep((frames[k] - frames[0]) / span)
        else:
            dt_next = max(1e-4, frames[2] - frames[1])
            dt_first = max(1e-4, frames[1] - frames[0])
            vel = max(-0.25, min(0.25, (vals[1] - vals[2]) / dt_next))
            ex = vals[1] + vel * dt_first
            err = vals[0] - ex
            for k in range(1, m - 1):
                if fc.keyframe_points[idxs[k]].type != "GENERATED":
                    continue
                vals[k] += err * _smootherstep((frames[-1] - frames[k]) / span)

    # 2) 軽量 2-pass 3-tap スムージングで離散段差を均す
    for _pass in range(2):
        nxt = list(vals)
        for k in range(1, m - 1):
            if fc.keyframe_points[idxs[k]].type != "GENERATED":
                continue
            dist = abs(b_frame - frames[k])
            prox = max(0.0, 1.0 - dist / max(1.0, float(smooth_width)))
            blend = 0.20 + 0.45 * prox
            avg = 0.25 * vals[k - 1] + 0.5 * vals[k] + 0.25 * vals[k + 1]
            nxt[k] = vals[k] * (1.0 - blend) + avg * blend
        vals = nxt

    for k in range(1, m - 1):
        kp = fc.keyframe_points[idxs[k]]
        if kp.type == "GENERATED":
            kp.co.y = vals[k]
    fc.update()


def _smooth_boundary_transitions(
    rig: bpy.types.Object,
    bone_names: Sequence[str],
    boundary_frames: Sequence[Tuple[int, str]],
    *,
    smooth_width: int,
    foot_lock: bool = True,
) -> None:
    """境界 (user key 等) の内側にある AI 生成キーを速度連続フェザリング＋平滑化し、カクつきを抑える。

    boundary_frames: [(frame, side), ...]
      side == "LEFT":  [frame .. frame + smooth_width] を対象（frame 側固定）。
      side == "RIGHT": [frame - smooth_width .. frame] を対象（frame 側固定）。
    """
    if smooth_width <= 1 or not boundary_frames:
        return
    ad = rig.animation_data
    act = ad.action if ad is not None else None
    if act is None:
        return

    q_id = Quaternion((1.0, 0.0, 0.0, 0.0))
    max_vel_rad = math.radians(15.0)

    for b_frame, side in boundary_frames:
        if side == "RIGHT":
            win_lo, win_hi = float(b_frame - smooth_width), float(b_frame)
        else:
            win_lo, win_hi = float(b_frame), float(b_frame + smooth_width)

        for bn in bone_names:
            # 1) クォータニオン (4チャンネル同時 SLERP フェザリング＋2パス平滑)
            dp_q = f'pose.bones["{bn}"].rotation_quaternion'
            fcs_q = [act.fcurves.find(dp_q, index=i) for i in range(4)]
            if all(fcs_q):
                n_kps = len(fcs_q[0].keyframe_points)
                if n_kps >= 3 and all(len(fc.keyframe_points) == n_kps for fc in fcs_q):
                    idxs = [
                        i for i in range(n_kps)
                        if (win_lo - 0.1) <= fcs_q[0].keyframe_points[i].co.x <= (win_hi + 0.1)
                    ]
                    m = len(idxs)
                    if m >= 3:
                        frames = [float(fcs_q[0].keyframe_points[i].co.x) for i in idxs]
                        quats = [
                            Quaternion(tuple(fc.keyframe_points[i].co.y for fc in fcs_q)).normalized()
                            for i in idxs
                        ]
                        for k in range(1, m):
                            if quats[k - 1].dot(quats[k]) < 0.0:
                                quats[k] = -quats[k]

                        span = max(1e-4, frames[-1] - frames[0])
                        if m >= 4:
                            if side == "RIGHT":
                                q_vel = (quats[-2] @ quats[-3].inverted()).normalized()
                                if q_vel.angle > max_vel_rad:
                                    q_vel = q_id.slerp(q_vel, max_vel_rad / q_vel.angle)
                                dt_r = (frames[-1] - frames[-2]) / max(1e-4, frames[-2] - frames[-3])
                                q_ex = (q_id.slerp(q_vel, min(1.5, dt_r)) @ quats[-2]).normalized()
                                q_err = (quats[-1] @ q_ex.inverted()).normalized()
                                if q_err.w < 0.0:
                                    q_err = -q_err
                                for k in range(1, m - 1):
                                    if fcs_q[0].keyframe_points[idxs[k]].type != "GENERATED":
                                        continue
                                    w = _smootherstep((frames[k] - frames[0]) / span)
                                    quats[k] = (q_id.slerp(q_err, w) @ quats[k]).normalized()
                            else:
                                q_vel = (quats[1] @ quats[2].inverted()).normalized()
                                if q_vel.angle > max_vel_rad:
                                    q_vel = q_id.slerp(q_vel, max_vel_rad / q_vel.angle)
                                dt_r = (frames[1] - frames[0]) / max(1e-4, frames[2] - frames[1])
                                q_ex = (q_id.slerp(q_vel, min(1.5, dt_r)) @ quats[1]).normalized()
                                q_err = (quats[0] @ q_ex.inverted()).normalized()
                                if q_err.w < 0.0:
                                    q_err = -q_err
                                for k in range(1, m - 1):
                                    if fcs_q[0].keyframe_points[idxs[k]].type != "GENERATED":
                                        continue
                                    w = _smootherstep((frames[-1] - frames[k]) / span)
                                    quats[k] = (q_id.slerp(q_err, w) @ quats[k]).normalized()
                            for k in range(1, m):
                                if quats[k - 1].dot(quats[k]) < 0.0:
                                    quats[k] = -quats[k]

                        for _pass in range(2):
                            nxt = list(quats)
                            for k in range(1, m - 1):
                                if fcs_q[0].keyframe_points[idxs[k]].type != "GENERATED":
                                    continue
                                dist = abs(float(b_frame) - frames[k])
                                prox = max(0.0, 1.0 - dist / max(1.0, float(smooth_width)))
                                blend = 0.20 + 0.45 * prox
                                q_avg = (quats[k - 1] * 0.25 + quats[k] * 0.5 + quats[k + 1] * 0.25).normalized()
                                if quats[k].dot(q_avg) < 0.0:
                                    q_avg = -q_avg
                                nxt[k] = quats[k].slerp(q_avg, blend)
                            quats = nxt

                        for k in range(1, m - 1):
                            kp_idx = idxs[k]
                            if fcs_q[0].keyframe_points[kp_idx].type != "GENERATED":
                                continue
                            qv = quats[k]
                            for ch, fc in enumerate(fcs_q):
                                fc.keyframe_points[kp_idx].co.y = qv[ch]
                        for fc in fcs_q:
                            fc.update()

            # 2) オイラー角 (XYZ 等 3 チャンネル)
            dp_e = f'pose.bones["{bn}"].rotation_euler'
            for ch in range(3):
                fc = act.fcurves.find(dp_e, index=ch)
                if fc is not None:
                    _feather_and_smooth_scalar_fc(fc, float(b_frame), side, win_lo, win_hi, smooth_width)

            # 3) ロケーション (foot_lock 有効時の foot_ik.L/R の X,Y は接地ズレ防止のためスキップ)
            dp_l = f'pose.bones["{bn}"].location'
            for ch in range(3):
                if foot_lock and bn in ("foot_ik.L", "foot_ik.R") and ch in (0, 1):
                    continue
                fc = act.fcurves.find(dp_l, index=ch)
                if fc is not None:
                    _feather_and_smooth_scalar_fc(fc, float(b_frame), side, win_lo, win_hi, smooth_width)


# ---------------------------------------------------------------------------
# 腕 IK/FK 切替・FK->IK スナップ・床接地
# ---------------------------------------------------------------------------

def _keyframe_switch_prop_if_animated(
    rig: bpy.types.Object,
    bone_name: str,
    prop_name: str,
    frame: int,
) -> bool:
    """IK_FK / pole_vector 等のスイッチ系カスタムプロパティに既存 F-Curve がある場合のみ現在値をキー打ちする。

    中間フレームで 0.5 のような中途半端な補間値にならないよう、打ったキーおよび値が異なる直前キーを CONSTANT に揃える。
    """
    ad = rig.animation_data
    action = ad.action if ad is not None else None
    if action is None:
        return False
    dp = f'pose.bones["{bone_name}"]["{prop_name}"]'
    fc = action.fcurves.find(dp)
    if fc is None:
        return False
    pb = rig.pose.bones.get(bone_name)
    if pb is None or prop_name not in pb:
        return False

    pb.keyframe_insert(data_path=f'["{prop_name}"]', frame=int(frame), group=bone_name)
    fc = action.fcurves.find(dp)
    if fc is not None:
        cur_kp = None
        prev_kp = None
        for kp in fc.keyframe_points:
            if abs(kp.co.x - frame) < 0.1:
                cur_kp = kp
            elif kp.co.x < frame - 0.1:
                if prev_kp is None or kp.co.x > prev_kp.co.x:
                    prev_kp = kp
        if cur_kp is not None:
            cur_kp.interpolation = "CONSTANT"
            if prev_kp is not None and abs(prev_kp.co.y - cur_kp.co.y) > 1e-4:
                prev_kp.interpolation = "CONSTANT"
        fc.update()
    return True


def _has_bone_rot_fcurve(action: Optional[bpy.types.Action], bone_name: str) -> bool:
    if action is None:
        return False
    prefix = f'pose.bones["{bone_name}"].rotation_'
    return any(fc.data_path.startswith(prefix) for fc in action.fcurves)


def _has_bone_any_transform_fcurve(action: Optional[bpy.types.Action], bone_name: str) -> bool:
    if action is None:
        return False
    prefix = f'pose.bones["{bone_name}"].'
    return any(fc.data_path.startswith(prefix) for fc in action.fcurves)


def _enable_ik_pole_vectors(
    rig: bpy.types.Object,
    *,
    check_arms: bool = True,
    check_legs: bool = True,
    keyframe_if_animated_frame: Optional[int] = None,
) -> None:
    """IK モードの四肢で Rigify の `pole_vector` (Toggle Pole) を安全に ON にする。

    Rigify は既定で pole_vector=False のため、ON にしないと `upper_arm_ik_target` /
    `thigh_ik_target` が非表示かつ IK 制約が無効のままになり肘・膝の向きが反映されない。
    """
    if rig is None or rig.type != "ARMATURE":
        return
    pbones = rig.pose.bones
    targets: List[str] = []
    if check_arms:
        targets.extend(("upper_arm_parent.L", "upper_arm_parent.R"))
    if check_legs:
        targets.extend(("thigh_parent.L", "thigh_parent.R"))

    changed = False
    for pnm in targets:
        pb = pbones.get(pnm)
        if pb is None or "pole_vector" not in pb:
            continue
        if float(pb.get("IK_FK", 0.0)) >= 0.5:
            continue
        cur = pb["pole_vector"]
        if isinstance(cur, bool):
            on_val = True
        elif isinstance(cur, int):
            on_val = 1
        else:
            on_val = 1.0
        if not bool(cur):
            pb["pole_vector"] = on_val
            changed = True
        if keyframe_if_animated_frame is not None:
            _keyframe_switch_prop_if_animated(rig, pnm, "pole_vector", int(keyframe_if_animated_frame))
    if changed:
        rig.update_tag(refresh={"DATA"})


def apply_arm_mode_to_rig(
    rig: bpy.types.Object,
    arm_mode: str,
    *,
    keyframe_if_animated_frame: Optional[int] = None,
) -> None:
    """arm_mode ('IK' / 'FK' / 'KEEP') に応じて腕の IK_FK と Bone Collections 表示を切り替える。"""
    if rig is None or rig.type != "ARMATURE" or arm_mode == "KEEP":
        return
    use_fk = (arm_mode == "FK")
    ik_fk_val = 1.0 if use_fk else 0.0
    pbones = rig.pose.bones
    colls = rig.data.collections

    for side in ("L", "R"):
        sfx = f".{side}"
        pnm = f"upper_arm_parent{sfx}"
        if pb := pbones.get(pnm):
            pb["IK_FK"] = ik_fk_val
            if keyframe_if_animated_frame is not None:
                _keyframe_switch_prop_if_animated(rig, pnm, "IK_FK", int(keyframe_if_animated_frame))
        if c_ik := colls.get(f"Arm.{side} (IK)"):
            c_ik.is_visible = not use_fk
        if c_fk := colls.get(f"Arm.{side} (FK)"):
            c_fk.is_visible = use_fk
    if not use_fk:
        _enable_ik_pole_vectors(
            rig,
            check_arms=True,
            check_legs=False,
            keyframe_if_animated_frame=keyframe_if_animated_frame,
        )
    rig.update_tag(refresh={"DATA"})


def _get_rest_foot_floor_z(rig: bpy.types.Object) -> float:
    """レストポーズ時の足先・つま先・ヒール底の最下 Z（靴底・ブーツ底の厚みを維持するための基準値）。"""
    bones = rig.data.bones
    zs: List[float] = []
    for nm in (
        "ORG-foot.L", "ORG-foot.R",
        "ORG-toe_ik.L", "ORG-toe_ik.R", "ORG-toe.L", "ORG-toe.R",
        "ORG-Bip001Heel0.L", "ORG-Bip001Heel0.R",
    ):
        b = bones.get(nm)
        if b is not None:
            zs.append(float(b.head_local.z))
            zs.append(float(b.tail_local.z))
    if not zs:
        for nm in ("foot_fk.L", "foot_fk.R", "toe_fk.L", "toe_fk.R"):
            b = bones.get(nm)
            if b is not None:
                zs.append(float(b.head_local.z))
                zs.append(float(b.tail_local.z))
    return min(zs) if zs else 0.02


def _get_side_foot_min_z(rig: bpy.types.Object, sfx: str) -> Optional[float]:
    pbones = rig.pose.bones
    zs: List[float] = []
    for nm in (f"ORG-foot{sfx}", f"ORG-toe_ik{sfx}", f"ORG-toe{sfx}", f"ORG-Bip001Heel0{sfx}"):
        pb = pbones.get(nm)
        if pb is not None:
            zs.append(float(pb.head.z))
            zs.append(float(pb.tail.z))
    if not zs:
        for nm in (f"foot_fk{sfx}", f"toe_fk{sfx}"):
            pb = pbones.get(nm)
            if pb is not None:
                zs.append(float(pb.head.z))
                zs.append(float(pb.tail.z))
    return min(zs) if zs else None


def _compute_pole_position(
    root_p: Vector, mid_p: Vector, end_p: Vector, fallback_dir: Vector, pole_dist: float
) -> Vector:
    line = end_p - root_p
    line_len = line.length
    if line_len > 1e-5:
        proj = root_p + line * ((mid_p - root_p).dot(line) / (line_len * line_len))
        bend = mid_p - proj
    else:
        bend = Vector((0.0, 0.0, 0.0))
    pdir = bend.normalized() if bend.length > 1e-4 else (
        fallback_dir.normalized() if fallback_dir.length > 1e-5 else Vector((0.0, -1.0, 0.0))
    )
    return mid_p + pdir * pole_dist


def _rot_err_deg(m1: Matrix, m2: Matrix) -> float:
    q1 = m1.to_quaternion().normalized()
    q2 = m2.to_quaternion().normalized()
    return math.degrees(2.0 * math.acos(min(1.0, abs(q1.dot(q2)))))


def _solve_ik_pole_for_chain(
    context: bpy.types.Context,
    rig: bpy.types.Object,
    fk_first: bpy.types.PoseBone,
    fk_mid: bpy.types.PoseBone,
    fk_end: bpy.types.PoseBone,
    ik_first: bpy.types.PoseBone,
    ik_last: bpy.types.PoseBone,
    pole: bpy.types.PoseBone,
    fallback_dir: Vector,
) -> None:
    """実際の IK ソルバを解析的に 1〜2 ステップ評価してポール位置を厳密解決し、FK と IK の肘／膝を一致させる。

    - 標準 Rigify (pole_angle=-90°) だけでなく、任意の pole_angle や MMR 等の逆プリベンドリグ
      (+90° / -2° 逆反り) でも 150°〜180° の肘・膝捻じれを防ぎ、最小誤差となるポール位置とヒンジ方向を自動解決する。
    """
    m0 = fk_first.matrix.copy()
    m1 = fk_mid.matrix.copy()
    a = m0.to_translation()
    e = m1.to_translation()
    c = fk_end.matrix.to_translation()
    ikv = c - a
    if ikv.length < 1e-5:
        return

    ikv_n = ikv.normalized()
    proj = a + ikv * ((e - a).dot(ikv) / ikv.length_squared)
    bend = e - proj
    is_bent = bend.length > 1e-3
    if is_bent:
        pv0 = bend.normalized()
    else:
        fb = fallback_dir - ikv_n * fallback_dir.dot(ikv_n)
        if fb.length > 1e-4:
            pv0 = fb.normalized()
        else:
            tv = Vector((1.0, 0.0, 0.0)) if abs(ikv_n.x) < abs(ikv_n.y) else Vector((0.0, 1.0, 0.0))
            pv0 = ikv_n.cross(tv).normalized()

    chain_len = ik_first.vector.length + ik_last.vector.length
    pole_dist = max(0.20, chain_len * 0.90)

    def place_pole(theta: float) -> Tuple[float, float, float, float]:
        pvi = (Matrix.Rotation(theta, 4, ikv_n) @ pv0) * pole_dist
        pole_loc = a + ikv * 0.5 + pvi
        lmat = rig.convert_space(
            pose_bone=pole,
            matrix=Matrix.Translation(pole_loc),
            from_space="POSE",
            to_space="LOCAL",
        )
        pole.location = lmat.to_translation()
        rig.update_tag(refresh={"DATA"})
        context.view_layer.update()
        eu = _rot_err_deg(m0, ik_first.matrix)
        ef = _rot_err_deg(m1, ik_last.matrix)
        epos = (e - ik_last.matrix.to_translation()).length
        return (eu + 0.5 * ef + epos * 400.0, eu, ef, epos)

    def _compute_delta_theta() -> float:
        """現在の IK 肘／膝平面と目標 FK 平面との ikv_n 周り符号付き角度差を 1 回で解析算出する。"""
        if is_bent:
            cur_e = ik_last.matrix.to_translation()
            cur_v = (cur_e - a) - ikv_n * (cur_e - a).dot(ikv_n)
            if cur_v.length > 1e-4:
                cur_n = cur_v.normalized()
                return math.atan2(cur_n.cross(pv0).dot(ikv_n), cur_n.dot(pv0))
        # 直線に近い場合は ik_first のローカル X 軸を m0 のローカル X 軸へ ikv_n 周りで直接合わせる
        cur_x = ik_first.matrix.to_3x3().normalized().col[0]
        tgt_x = m0.to_3x3().normalized().col[0]
        cur_xp = cur_x - ikv_n * cur_x.dot(ikv_n)
        tgt_xp = tgt_x - ikv_n * tgt_x.dot(ikv_n)
        if cur_xp.length > 1e-4 and tgt_xp.length > 1e-4:
            cur_xn, tgt_xn = cur_xp.normalized(), tgt_xp.normalized()
            return math.atan2(cur_xn.cross(tgt_xn).dot(ikv_n), cur_xn.dot(tgt_xn))
        return 0.0

    def solve_for_current_hinge() -> Tuple[float, float, float, float, float]:
        """現在の ik_last ヒンジ設定に対して解析的にポール角度を 1〜2 ステップで収束させる。"""
        th = 0.0
        sc, eu, ef, ep = place_pole(th)
        if eu < 0.8 and ep < 0.005:
            return (sc, eu, ef, ep, th)
        dth = _compute_delta_theta()
        if abs(dth) > 1e-3:
            th2 = th + dth
            sc2, eu2, ef2, ep2 = place_pole(th2)
            if sc2 < sc:
                sc, eu, ef, ep, th = sc2, eu2, ef2, ep2, th2
                # 非直線・ボーンロール差がある場合の 1 回だけ微調整
                if eu > 1.0 or ep > 0.008:
                    dth2 = _compute_delta_theta()
                    if 1e-3 < abs(dth2) < math.radians(45.0):
                        sc3, eu3, ef3, ep3 = place_pole(th + dth2)
                        if sc3 < sc:
                            sc, eu, ef, ep, th = sc3, eu3, ef3, ep3, th + dth2
        return (sc, eu, ef, ep, th)

    # 1) まず現在の ik_last ローカル回転のまま解析的に解決 (通常リグ・2F目以降は 1〜2 更新で完了)
    orig_ik_last_pose = _capture_pbone_local_pose(ik_last)
    best_sc, best_eu, _best_ef, best_ep, best_th = solve_for_current_hinge()
    if best_eu < 35.0 and best_ep < 0.03:
        place_pole(best_th)
        return

    # 2) 逆プリベンド等でヒンジが裏返った場合: アクティブ IK ヒンジ軸へ最小プリベンド回転ヒントを与えて解決
    free_axes = [
        i for i, locked in enumerate((ik_last.lock_ik_x, ik_last.lock_ik_y, ik_last.lock_ik_z)) if not locked
    ]
    hinge_idx = free_axes[0] if free_axes else 0
    hinge_vec = Vector((
        1.0 if hinge_idx == 0 else 0.0,
        1.0 if hinge_idx == 1 else 0.0,
        1.0 if hinge_idx == 2 else 0.0,
    ))
    rel_fk = (m0.to_3x3().normalized().transposed() @ m1.to_3x3().normalized()).to_euler("XYZ")
    hint_sign = 1.0 if rel_fk[hinge_idx] >= 0.0 else -1.0

    best_hint: Optional[float] = None
    for hint_rad in (hint_sign * math.radians(30.0), -hint_sign * math.radians(30.0), 0.0):
        _set_pbone_rotation_basis(ik_last, Quaternion(hinge_vec, hint_rad).to_matrix())
        sc, eu, _ef, ep, th = solve_for_current_hinge()
        if sc < best_sc:
            best_sc, best_eu, best_ep, best_th, best_hint = sc, eu, ep, th, hint_rad
            if eu < 35.0 and ep < 0.03:
                break

    if best_hint is None:
        _restore_pbone_local_pose(ik_last, orig_ik_last_pose)
    else:
        _set_pbone_rotation_basis(ik_last, Quaternion(hinge_vec, best_hint).to_matrix())
    place_pole(best_th)


def _snap_limbs_fk_to_ik(
    context: bpy.types.Context,
    rig: bpy.types.Object,
    *,
    snap_arms: bool = True,
    snap_legs: bool = True,
) -> None:
    """FK 状態かつ床接地完了後に、全四肢 IK コントローラへ厳密スナップする。"""
    pbones = rig.pose.bones
    bones = rig.data.bones
    context.view_layer.update()

    # ポールターゲット IK 制約を実評価できるよう、スナップ中のみ一時的に pole_vector を有効化する
    saved_pole_props: Dict[str, object] = {}
    parent_names: List[str] = []
    if snap_arms:
        parent_names.extend(("upper_arm_parent.L", "upper_arm_parent.R"))
    if snap_legs:
        parent_names.extend(("thigh_parent.L", "thigh_parent.R"))
    for pnm in parent_names:
        pb = pbones.get(pnm)
        if pb is not None and "pole_vector" in pb:
            cur = pb["pole_vector"]
            saved_pole_props[pnm] = cur
            if not bool(cur):
                pb["pole_vector"] = True if isinstance(cur, bool) else (1 if isinstance(cur, int) else 1.0)
    if saved_pole_props:
        rig.update_tag(refresh={"DATA"})
        context.view_layer.update()

    try:
        # Arms
        if snap_arms:
            for sfx in (".L", ".R"):
                u_fk = pbones.get(f"upper_arm_fk{sfx}")
                f_fk = pbones.get(f"forearm_fk{sfx}")
                h_fk = pbones.get(f"hand_fk{sfx}")
                h_ik = pbones.get(f"hand_ik{sfx}")
                u_ik = pbones.get(f"upper_arm_ik{sfx}")
                f_ik = pbones.get(f"MCH-forearm_ik{sfx}")
                pole = pbones.get(f"upper_arm_ik_target{sfx}")
                if not (u_fk and f_fk and h_fk and h_ik):
                    continue

                if piv := pbones.get(f"hand_ik_pivot{sfx}"):
                    piv.matrix_basis = Matrix.Identity(4)

                rest_offset = h_fk.bone.matrix_local.inverted() @ h_ik.bone.matrix_local
                _set_pbone_target_arm_matrix(
                    context, h_ik, h_fk.matrix @ rest_offset, apply_rotation=True, apply_location=True
                )

                if u_ik is not None:
                    u_ik.matrix_basis = Matrix.Identity(4)
                    _set_pbone_target_arm_matrix(
                        context, u_ik, Matrix.Translation(u_fk.matrix.to_translation()),
                        apply_rotation=False, apply_location=True,
                    )

                context.view_layer.update()

                if pole is not None:
                    rest_elbow = bones[f"forearm_fk{sfx}"].head_local
                    rest_pole = pole.bone.head_local
                    fallback = u_fk.matrix.to_3x3() @ (rest_pole - rest_elbow)
                    if u_ik is not None and f_ik is not None:
                        _solve_ik_pole_for_chain(context, rig, u_fk, f_fk, h_fk, u_ik, f_ik, pole, fallback)
                    else:
                        pole_dist = min(0.50, max(0.28, (rest_pole - rest_elbow).length * 0.6))
                        pole_pos = _compute_pole_position(
                            u_fk.head.copy(), f_fk.head.copy(), h_fk.head.copy(), fallback, pole_dist
                        )
                        _set_pbone_target_arm_matrix(
                            context, pole, Matrix.Translation(pole_pos), apply_rotation=False, apply_location=True
                        )

        # Legs
        if snap_legs:
            for sfx in (".L", ".R"):
                th_fk = pbones.get(f"thigh_fk{sfx}")
                sh_fk = pbones.get(f"shin_fk{sfx}")
                ft_fk = pbones.get(f"foot_fk{sfx}")
                to_fk = pbones.get(f"toe_fk{sfx}")
                ft_ik = pbones.get(f"foot_ik{sfx}")
                to_ik = pbones.get(f"toe_ik{sfx}")
                th_ik = pbones.get(f"thigh_ik{sfx}")
                sh_ik = pbones.get(f"MCH-shin_ik{sfx}")
                spin_ik = pbones.get(f"foot_spin_ik{sfx}")
                heel_ik = pbones.get(f"foot_heel_ik{sfx}")
                pole = pbones.get(f"thigh_ik_target{sfx}")
                if not (th_fk and sh_fk and ft_fk and ft_ik):
                    continue

                if spin_ik is not None:
                    _zero_pbone_rotation(spin_ik)
                if heel_ik is not None:
                    _zero_pbone_rotation(heel_ik)
                if piv := pbones.get(f"foot_ik_pivot{sfx}"):
                    piv.matrix_basis = Matrix.Identity(4)

                rest_offset = ft_fk.bone.matrix_local.inverted() @ ft_ik.bone.matrix_local
                _set_pbone_target_arm_matrix(
                    context, ft_ik, ft_fk.matrix @ rest_offset, apply_rotation=True, apply_location=True
                )

                if th_ik is not None:
                    th_ik.matrix_basis = Matrix.Identity(4)
                    _set_pbone_target_arm_matrix(
                        context, th_ik, Matrix.Translation(th_fk.matrix.to_translation()),
                        apply_rotation=False, apply_location=True,
                    )

                context.view_layer.update()

                if to_fk is not None and to_ik is not None:
                    toe_off = to_fk.bone.matrix_local.inverted() @ to_ik.bone.matrix_local
                    _set_pbone_target_arm_matrix(
                        context, to_ik, to_fk.matrix @ toe_off, apply_rotation=True, apply_location=False
                    )

                if pole is not None:
                    rest_knee = bones[f"shin_fk{sfx}"].head_local
                    rest_pole = pole.bone.head_local
                    fallback = th_fk.matrix.to_3x3() @ (rest_pole - rest_knee)
                    if th_ik is not None and sh_ik is not None:
                        _solve_ik_pole_for_chain(context, rig, th_fk, sh_fk, ft_fk, th_ik, sh_ik, pole, fallback)
                    else:
                        pole_dist = min(0.60, max(0.32, (rest_pole - rest_knee).length * 0.6))
                        pole_pos = _compute_pole_position(
                            th_fk.head.copy(), sh_fk.head.copy(), ft_fk.head.copy(), fallback, pole_dist
                        )
                        _set_pbone_target_arm_matrix(
                            context, pole, Matrix.Translation(pole_pos), apply_rotation=False, apply_location=True
                        )
    finally:
        for pnm, orig_val in saved_pole_props.items():
            if pb := pbones.get(pnm):
                pb["pole_vector"] = orig_val
        if saved_pole_props:
            rig.update_tag(refresh={"DATA"})

    context.view_layer.update()


def _extract_yaw_matrix(rot3: Matrix) -> Matrix:
    """アーマチュア空間 (Z-up) の 3x3 回転から Z 軸 Yaw 成分のみを抽出する。"""
    fwd = rot3 @ Vector((0.0, -1.0, 0.0))
    fwd_xy = Vector((fwd.x, fwd.y, 0.0))
    if fwd_xy.length < 1e-4:
        return Matrix.Identity(3)
    yaw = math.atan2(fwd_xy.x, -fwd_xy.y)
    return Matrix.Rotation(yaw, 3, "Z")


def _damp_tilt_keep_yaw(rot3: Matrix, tilt_scale: float = 0.35, max_tilt_deg: float = 12.0) -> Matrix:
    """Yaw を維持しつつ Pitch/Roll の傾きだけを減衰・クランプする。"""
    r_yaw = _extract_yaw_matrix(rot3)
    r_tilt = rot3 @ r_yaw.transposed()
    q_tilt = r_tilt.to_quaternion().normalized()
    axis, angle = q_tilt.to_axis_angle()
    new_angle = min(math.radians(max_tilt_deg), abs(angle) * tilt_scale)
    if new_angle < 1e-5:
        return r_yaw
    q_damped = Quaternion(axis, math.copysign(new_angle, angle))
    return q_damped.to_matrix() @ r_yaw


def _soft_clavicle_delta(
    d_chest: Matrix,
    d_clav: Matrix,
    *,
    scale: float = 0.65,
    max_deg: float = 22.0,
) -> Matrix:
    """胸に対する鎖骨の相対回転のみを緩和・クランプして返す（レスト位置差の _align_rot は掛けない）。"""
    rel = d_chest.transposed() @ d_clav
    q_rel = rel.to_quaternion().normalized()
    axis, angle = q_rel.to_axis_angle()
    new_angle = min(math.radians(max_deg), abs(angle) * scale)
    if new_angle < 1e-5:
        return d_chest
    q_soft = Quaternion(axis, math.copysign(new_angle, angle))
    return d_chest @ q_soft.to_matrix()


def _compute_standing_balance_fix(
    p_root: Optional[Vector],
    p_chest: Optional[Vector],
    p_lfoot: Optional[Vector],
    p_rfoot: Optional[Vector],
    *,
    geo_unc_deg: float = 90.0,
) -> Matrix:
    """両足立ちポーズで単眼カメラ推定由来の前後・左右の倒れ込みを重心 (CoM) 基準で水平化する。

    背骨の S 字カーブや肩の傾きは保ったまま、両足中点 -> 重心 (pelvis 55% + chest 45%) の
    全体傾きのみを重力軸 (+Z) へ整列する。片足キック・ジャンプ・ダンス等は対象外にする。
    """
    if not (p_root and p_chest and p_lfoot and p_rfoot):
        return Matrix.Identity(3)
    if (p_chest.z - p_root.z) < 0.05:
        return Matrix.Identity(3)

    low_foot_z = min(p_lfoot.z, p_rfoot.z)
    leg_h = p_root.z - low_foot_z
    if leg_h < 0.30:
        return Matrix.Identity(3)
    # 両足とも腰より十分下にあり、かつ左右高さ差が立ちポーズ範囲内
    if (p_root.z - p_lfoot.z) < 0.35 * leg_h or (p_root.z - p_rfoot.z) < 0.35 * leg_h:
        return Matrix.Identity(3)
    if abs(p_lfoot.z - p_rfoot.z) > 0.34:
        return Matrix.Identity(3)

    p_com = p_root * 0.55 + p_chest * 0.45
    p_sup = (p_lfoot + p_rfoot) * 0.5
    v_com = p_com - p_sup
    if v_com.length < 0.25 or v_com.z <= 0.25 * v_com.length:
        return Matrix.Identity(3)

    v_dir = v_com.normalized()
    up = Vector((0.0, 0.0, 1.0))
    tilt_rad = v_dir.angle(up)
    if tilt_rad < math.radians(4.0) or tilt_rad > math.radians(48.0):
        return Matrix.Identity(3)

    q_fix = v_dir.rotation_difference(up)
    axis, angle = q_fix.to_axis_angle()
    # GeoCalib の確信度が高い実写背景では過度な補正を抑え、無地背景/未補正時はしっかり立て直す
    if geo_unc_deg <= 6.0 and tilt_rad < math.radians(14.0):
        factor = 0.55
    else:
        factor = 1.0
    clamped = min(math.radians(42.0), angle * factor)
    return Quaternion(axis, clamped).to_matrix()


def _flatten_planted_feet_ik(
    context: bpy.types.Context,
    rig: bpy.types.Object,
    sides: Sequence[str] = (".L", ".R"),
    *,
    max_tilt_deg: float = 45.0,
    floor_z: Optional[float] = None,
) -> None:
    """接地している foot_ik の靴底を床に対して水平化し、つま先の浮き/めり込みを解消する。"""
    context.view_layer.update()
    pbones = rig.pose.bones
    rest_floor_z = _get_rest_foot_floor_z(rig) if floor_z is None else float(floor_z)
    up = Vector((0.0, 0.0, 1.0))

    for sfx in sides:
        z_now = _get_side_foot_min_z(rig, sfx)
        if z_now is None or abs(z_now - rest_floor_z) > 0.035:
            continue

        ft_ik = pbones.get(f"foot_ik{sfx}")
        to_ik = pbones.get(f"toe_ik{sfx}")
        if ft_ik is None:
            continue

        cur_rot = ft_ik.matrix.to_3x3().normalized()
        rest_rot = ft_ik.bone.matrix_local.to_3x3().normalized()
        delta_ft = cur_rot @ rest_rot.transposed()
        up_now = (delta_ft @ up).normalized()
        tilt = up_now.angle(up)
        if math.radians(0.5) < tilt <= math.radians(max_tilt_deg):
            r_flat = up_now.rotation_difference(up).to_matrix()
            target_rot = r_flat @ cur_rot
            _set_pbone_target_arm_matrix(
                context, ft_ik, target_rot.to_4x4(), apply_rotation=True, apply_location=False
            )
            if to_ik is not None:
                _zero_pbone_rotation(to_ik)
            context.view_layer.update()

        z_after = _get_side_foot_min_z(rig, sfx)
        if z_after is not None and abs(z_after - rest_floor_z) > 0.0015:
            _translate_pbone_arm(context, ft_ik, Vector((0.0, 0.0, rest_floor_z - z_after)))
            context.view_layer.update()

    # 靴底水平化で脚がわずかに伸び切った場合は torso を最小量だけ下げて IK 誤差 0 を維持
    max_stretch = 0.0
    for sfx in sides:
        ft_ik = pbones.get(f"foot_ik{sfx}")
        org_ft = pbones.get(f"ORG-foot{sfx}")
        if ft_ik is not None and org_ft is not None:
            dz_err = org_ft.head.z - ft_ik.head.z
            if dz_err > max_stretch:
                max_stretch = dz_err
    if max_stretch > 0.003:
        torso = pbones.get("torso")
        if torso is not None:
            _translate_pbone_arm(context, torso, Vector((0.0, 0.0, -(max_stretch + 0.003))))
            context.view_layer.update()


def _ground_fk_torso_to_floor(
    context: bpy.types.Context, rig: bpy.types.Object, *, floor_z: Optional[float] = None
) -> float:
    """FK 状態のままで、最も低い足先が床基準高さ（root 位置考慮）に一致するよう torso を上下移動する。"""
    context.view_layer.update()
    rest_floor_z = _get_rest_foot_floor_z(rig) if floor_z is None else float(floor_z)
    zs = [z for z in (_get_side_foot_min_z(rig, ".L"), _get_side_foot_min_z(rig, ".R")) if z is not None]
    if not zs:
        return 0.0
    shift_z = rest_floor_z - min(zs)
    torso = rig.pose.bones.get("torso")
    if torso is not None and abs(shift_z) > 1e-5:
        _translate_pbone_arm(context, torso, Vector((0.0, 0.0, shift_z)))
        context.view_layer.update()
    return shift_z


def _apply_auto_both_feet_grounding(
    context: bpy.types.Context,
    rig: bpy.types.Object,
    max_gap_m: float = 0.24,
    *,
    floor_z: Optional[float] = None,
    root_scale: float = 1.0,
) -> None:
    """立ちポーズで片足だけ微妙に浮いた場合、IK で自然に両足接地させる。"""
    context.view_layer.update()
    pbones = rig.pose.bones
    bones = rig.data.bones
    rest_floor_z = _get_rest_foot_floor_z(rig) if floor_z is None else float(floor_z)

    z_l = _get_side_foot_min_z(rig, ".L")
    z_r = _get_side_foot_min_z(rig, ".R")
    if z_l is None or z_r is None or abs(z_l - z_r) < 0.004:
        return

    hi_sfx = ".L" if z_l > z_r else ".R"
    lo_sfx = ".R" if z_l > z_r else ".L"
    gap = (z_l - rest_floor_z) if hi_sfx == ".L" else (z_r - rest_floor_z)
    if gap <= 0.004 or gap > max_gap_m:
        return

    ft_ik = pbones.get(f"foot_ik{hi_sfx}")
    th_b = bones.get(f"thigh_fk{hi_sfx}")
    sh_b = bones.get(f"shin_fk{hi_sfx}")
    ft_b = bones.get(f"foot_fk{hi_sfx}")
    th_pb = pbones.get(f"ORG-thigh{hi_sfx}") or pbones.get(f"thigh_ik{hi_sfx}")
    if not (ft_ik and th_b and sh_b and ft_b and th_pb):
        return

    leg_len = ((sh_b.head_local - th_b.head_local).length + (ft_b.head_local - sh_b.head_local).length) * max(1e-4, float(root_scale))
    max_reach = leg_len * 0.992

    cur_ft_pos = ft_ik.matrix.to_translation()
    target_ft_pos = Vector((cur_ft_pos.x, cur_ft_pos.y, cur_ft_pos.z - gap))
    hip_pos = th_pb.head.copy()
    if (target_ft_pos - hip_pos).length > max_reach:
        horiz_sq = (target_ft_pos.x - hip_pos.x) ** 2 + (target_ft_pos.y - hip_pos.y) ** 2
        if horiz_sq < max_reach * max_reach:
            req_dz = math.sqrt(max_reach * max_reach - horiz_sq)
            drop_torso = min(gap, max(0.0, (hip_pos.z - target_ft_pos.z) - req_dz) + 0.005)
            torso = pbones.get("torso")
            if torso is not None and drop_torso > 1e-4:
                _translate_pbone_arm(context, torso, Vector((0.0, 0.0, -drop_torso)))
                context.view_layer.update()

    _translate_pbone_arm(context, ft_ik, Vector((0.0, 0.0, -gap)))
    context.view_layer.update()

    # つま先の沈み込み微補正
    for sfx in (hi_sfx, lo_sfx):
        z_now = _get_side_foot_min_z(rig, sfx)
        ik_pb = pbones.get(f"foot_ik{sfx}")
        if z_now is not None and ik_pb is not None and z_now < rest_floor_z - 0.003:
            _translate_pbone_arm(context, ik_pb, Vector((0.0, 0.0, rest_floor_z - z_now)))
            context.view_layer.update()


def _resolve_body_target_bones(
    rig: bpy.types.Object,
    *,
    arm_mode: str,
    include_torso: bool = True,
    include_legs: bool = True,
) -> Tuple[List[str], bool]:
    """指定 arm_mode ('KEEP' / 'IK' / 'FK') に対して書き込むべき全身コントローラ名と use_arm_fk を解決する。"""
    pbones = rig.pose.bones
    use_arm_fk = (arm_mode == "FK")
    if arm_mode == "KEEP":
        up_l = pbones.get("upper_arm_parent.L")
        up_r = pbones.get("upper_arm_parent.R")
        ik_fk_l = float(up_l.get("IK_FK", 0.0)) if up_l is not None else 0.0
        ik_fk_r = float(up_r.get("IK_FK", 0.0)) if up_r is not None else 0.0
        use_arm_fk = bool(ik_fk_l >= 0.5 or ik_fk_r >= 0.5)
        if not use_arm_fk:
            # プロパティ値が未設定/0 のままでも既存 Action が FK 腕にのみキーを持つ場合は FK とみなす
            action = rig.animation_data.action if rig.animation_data else None
            if action is not None:
                has_fk_key = any(
                    _has_bone_key_at_or_after(action, b, -1e6, ignore_generated=True)
                    or _has_bone_key_at_or_before(action, b, 1e6, ignore_generated=True)
                    for b in ARM_FK_BONES
                )
                has_ik_key = any(
                    _has_bone_key_at_or_after(action, b, -1e6, ignore_generated=True)
                    or _has_bone_key_at_or_before(action, b, 1e6, ignore_generated=True)
                    for b in ARM_IK_BONES
                )
                if has_fk_key and not has_ik_key:
                    use_arm_fk = True

    torso_bones = BODY_TORSO_BONES if include_torso else ("chest", "neck", "head", "shoulder.L", "shoulder.R")
    target_bones: List[str] = list(torso_bones)
    if include_legs:
        target_bones.extend(LEG_IK_BONES)
    target_bones.extend(ARM_FK_BONES if use_arm_fk else ARM_IK_BONES)
    return target_bones, use_arm_fk


def _keyframe_body_for_mode(
    rig: bpy.types.Object,
    frame: int,
    *,
    arm_mode: str,
    include_torso: bool = True,
    include_legs: bool = True,
) -> int:
    pbones = rig.pose.bones
    target_bones, _ = _resolve_body_target_bones(
        rig, arm_mode=arm_mode, include_torso=include_torso, include_legs=include_legs
    )

    loc_bones = {
        "torso", "hand_ik.L", "hand_ik.R", "upper_arm_ik_target.L", "upper_arm_ik_target.R",
        "foot_ik.L", "foot_ik.R", "thigh_ik_target.L", "thigh_ik_target.R",
    }
    rot_skip = {
        "upper_arm_ik_target.L", "upper_arm_ik_target.R",
        "thigh_ik_target.L", "thigh_ik_target.R",
    }

    count = 0
    for nm in target_bones:
        pb = pbones.get(nm)
        if pb is None:
            continue
        _keyframe_pbone(pb, frame, loc=(nm in loc_bones), rot=(nm not in rot_skip))
        count += 1
    return count


# ---------------------------------------------------------------------------
# 1. SAM 3D Body (MHR) ポーズ -> RIG-* 適用
# ---------------------------------------------------------------------------

def apply_mhr_pose_to_rig(
    context: bpy.types.Context,
    rig: bpy.types.Object,
    pose_data: Dict[str, object],
    *,
    include_hands: bool = True,
    arm_mode: str = "IK",
    ground_mode: str = "AUTO_BOTH",
    use_camera_calib: bool = True,
    missing_feet_mode: str = "NATURAL_STAND",
    level_tilt: bool = False,
    insert_keyframes: bool = True,
    frame: Optional[int] = None,
    camera_context_out: Optional[Dict[str, object]] = None,
) -> int:
    """worker_server の estimate_pose 結果を RIG-* へ適用する。

    arm_mode:          'IK' | 'FK' | 'KEEP'
    ground_mode:       'AUTO_BOTH' (立ちポーズ両足接地＋靴底水平化) | 'SINGLE' (最下足のみ接地) | 'OFF'
    use_camera_calib:  GeoCalib で推定したカメラ重力回転 (Pitch/Roll) を適用
    missing_feet_mode: 足が画像外で見切れている場合の挙動
                       'NATURAL_STAND' (自然立ちへ整形) | 'KEEP_CURRENT' (下半身維持) | 'USE_ESTIMATE' (推定のまま)
    """
    if rig is None or rig.type != "ARMATURE":
        raise ValueError("有効な Rigify アーマチュア (RIG-*) を指定してください。")

    rest_pos_raw: Dict[str, List[float]] = pose_data["rest_pos"]  # type: ignore[assignment]
    posed_pos_raw: Dict[str, List[float]] = pose_data["posed_pos"]  # type: ignore[assignment]
    delta_rots_raw: Dict[str, List[List[float]]] = pose_data["delta_rots"]  # type: ignore[assignment]
    cam_meta: Dict[str, object] = pose_data.get("camera") or {}  # type: ignore[assignment]
    feet_vis: Dict[str, object] = pose_data.get("feet_visibility") or {}  # type: ignore[assignment]

    any_foot_vis = bool(feet_vis.get("any_foot", True))
    use_natural_stand = (not any_foot_vis) and (missing_feet_mode == "NATURAL_STAND")
    keep_lower_body = (not any_foot_vis) and (missing_feet_mode == "KEEP_CURRENT")

    M_KB = _detect_basis_kb(rig)
    M_BK = M_KB.transposed()

    def src_pos(name: str, posed: bool = False) -> Optional[Vector]:
        tbl = posed_pos_raw if posed else rest_pos_raw
        arr = tbl.get(name)
        if arr is None:
            return None
        return M_KB @ Vector((arr[0], arr[1], arr[2]))

    def src_rest_dir(p_name: str, c_name: str, fallback: Vector) -> Vector:
        p = src_pos(p_name, False)
        c = src_pos(c_name, False)
        if p is not None and c is not None and (c - p).length > 1e-5:
            return (c - p).normalized()
        return fallback

    def src_delta(name: str) -> Matrix:
        arr = delta_rots_raw.get(name)
        if arr is None:
            return Matrix.Identity(3)
        m_yup = Matrix((arr[0], arr[1], arr[2]))
        return M_KB @ m_yup @ M_BK

    # 1) GeoCalib カメラ重力回転 (カメラ座標 -> 重力整列ワールド座標)
    R_grav_arm = Matrix.Identity(3)
    geo_unc_deg = float(cam_meta.get("gravity_unc_deg", 90.0)) if cam_meta else 90.0
    if use_camera_calib and cam_meta.get("calibrated") and cam_meta.get("R_grav_mhr"):
        r_raw = cam_meta["R_grav_mhr"]  # type: ignore[index]
        r_mhr = Matrix((r_raw[0], r_raw[1], r_raw[2]))
        r_cand = M_KB @ r_mhr @ M_BK
        # 無地背景等で不確かさが極端に高い場合は滑らかに減衰させて誤回転を防ぐ
        geo_w = 1.0 if geo_unc_deg <= 15.0 else max(0.0, min(1.0, (35.0 - geo_unc_deg) / 20.0))
        if geo_w > 1e-4:
            q_g = Quaternion((1.0, 0.0, 0.0, 0.0)).slerp(r_cand.to_quaternion().normalized(), geo_w)
            R_grav_arm = q_g.to_matrix()

    # 2) 重力整列後の追加傾き補正（明示的 level_tilt または立ちポーズ CoM 重心バランス補正）
    R_balance_arm = Matrix.Identity(3)
    p_root_g = (R_grav_arm @ src_pos("root", True)) if src_pos("root", True) is not None else None
    p_chest_g = (R_grav_arm @ src_pos("c_spine3", True)) if src_pos("c_spine3", True) is not None else None
    p_lfoot_g = (R_grav_arm @ src_pos("l_foot", True)) if src_pos("l_foot", True) is not None else None
    p_rfoot_g = (R_grav_arm @ src_pos("r_foot", True)) if src_pos("r_foot", True) is not None else None

    if level_tilt:
        if p_root_g is not None and p_chest_g is not None:
            up_vec = p_chest_g - p_root_g
            if up_vec.length > 1e-4:
                R_balance_arm = up_vec.normalized().rotation_difference(Vector((0.0, 0.0, 1.0))).to_matrix()
    elif ground_mode == "AUTO_BOTH" and not use_natural_stand and not keep_lower_body:
        R_balance_arm = _compute_standing_balance_fix(
            p_root_g, p_chest_g, p_lfoot_g, p_rfoot_g, geo_unc_deg=geo_unc_deg
        )

    R_world_fix = R_balance_arm @ R_grav_arm

    pbones = rig.pose.bones
    bones = rig.data.bones
    target_frame = context.scene.frame_current if frame is None else int(frame)
    context.view_layer.update()

    # root ポーズボーンの現在位置・回転・スケールをポーズ生成の原点として取得
    root_pb = pbones.get("root")
    if root_pb is not None:
        M_root_delta = root_pb.matrix @ root_pb.bone.matrix_local.inverted()
        R_root = M_root_delta.to_3x3().normalized()
        s_vec = M_root_delta.to_scale()
        root_scale = max(1e-4, (abs(s_vec.x) + abs(s_vec.y) + abs(s_vec.z)) / 3.0)
    else:
        M_root_delta = Matrix.Identity(4)
        R_root = Matrix.Identity(3)
        root_scale = 1.0

    rest_floor_z_local = _get_rest_foot_floor_z(rig)
    root_floor_z = float((M_root_delta @ Vector((0.0, 0.0, rest_floor_z_local))).z)

    # 下半身維持モード時は現在の torso 向きへ上半身の Yaw を合わせて捻れを防ぐ
    # 通常モード時は root ボーンの回転を原点向きとして適用する
    R_pose_origin = Matrix.Identity(3) if keep_lower_body else R_root
    R_upper_yaw_align = Matrix.Identity(3)
    torso_pb = pbones.get("torso")
    if keep_lower_body and torso_pb is not None:
        cur_torso_delta = (
            torso_pb.matrix.to_3x3().normalized()
            @ torso_pb.bone.matrix_local.to_3x3().normalized().transposed()
        )
        r_cur_yaw = _extract_yaw_matrix(cur_torso_delta)
        r_src_yaw = _extract_yaw_matrix(R_world_fix @ src_delta("root"))
        R_upper_yaw_align = r_cur_yaw @ r_src_yaw.transposed()

    def D(name: str) -> Matrix:
        return R_upper_yaw_align @ R_pose_origin @ R_world_fix @ src_delta(name)

    # 元の IK_FK 設定を退避し、対象リムのみ一時的に FK=1.0 へ切替
    saved_ik_fk: Dict[str, float] = {}
    parent_names = (
        ("upper_arm_parent.L", "upper_arm_parent.R")
        if keep_lower_body
        else ("upper_arm_parent.L", "upper_arm_parent.R", "thigh_parent.L", "thigh_parent.R")
    )
    for pnm in parent_names:
        pb = pbones.get(pnm)
        if pb is not None and "IK_FK" in pb:
            saved_ik_fk[pnm] = float(pb["IK_FK"])
            pb["IK_FK"] = 1.0
    rig.update_tag(refresh={"DATA"})
    context.view_layer.update()

    clear_spine = (
        ("chest", "Spine_fk", "Spine1_fk", "Spine2_fk")
        if keep_lower_body
        else ("hips", "chest", "Pelvis_fk", "Spine_fk", "Spine1_fk", "Spine2_fk")
    )
    for nm in clear_spine:
        if pb := pbones.get(nm):
            _zero_pbone_rotation(pb)
            pb.location = Vector((0.0, 0.0, 0.0))

    d_root = D("root")
    d_chest = D("c_spine3")
    d_neck = D("c_neck")
    d_head = D("c_head")

    hips_pb = pbones.get("hips")
    chest_pb = pbones.get("chest")

    mhr_root_rest = src_pos("root", False) or Vector((0.0, 0.0, 0.92))
    mhr_root_posed = src_pos("root", True) or mhr_root_rest
    mhr_low_foot_z = min(
        (src_pos("l_foot", False) or Vector((0, 0, 0.1))).z,
        (src_pos("r_foot", False) or Vector((0, 0, 0.1))).z,
    )
    mhr_pelvis_h = max(0.3, mhr_root_rest.z - mhr_low_foot_z)

    rig_pelvis_b = _pick_bone(rig, ("ORG-Pelvis", "torso"))
    rig_foot_b = _pick_bone(rig, ("ORG-foot.L", "foot_fk.L"))
    rig_pelvis_h = max(
        0.3, (rig_pelvis_b.head_local.z - rig_foot_b.head_local.z) if (rig_pelvis_b and rig_foot_b) else 0.9
    )
    scale_ratio = rig_pelvis_h / mhr_pelvis_h

    torso_rest_pos = torso_pb.bone.head_local.copy() if torso_pb else Vector((0.0, 0.0, rig_pelvis_h))
    torso_origin_pos = M_root_delta @ torso_rest_pos
    if not keep_lower_body:
        if use_natural_stand:
            d_root_use = _damp_tilt_keep_yaw(d_root, tilt_scale=0.30, max_tilt_deg=10.0)
            target_torso_pos = torso_origin_pos
        else:
            d_root_use = d_root
            rel_root = (M_root_delta.to_3x3() @ (R_world_fix @ (mhr_root_posed - mhr_root_rest))) * scale_ratio
            target_torso_pos = torso_origin_pos + rel_root
        _apply_armature_delta_to_pbone(context, torso_pb, d_root_use, set_location_arm=target_torso_pos)
        if hips_pb:
            _zero_pbone_rotation(hips_pb)
    else:
        d_root_use = d_root

    _apply_armature_delta_to_pbone(context, chest_pb, d_chest)
    _apply_armature_delta_to_pbone(context, pbones.get("neck"), d_neck)
    _apply_armature_delta_to_pbone(context, pbones.get("head"), d_head)

    # 左右肩・腕 (FK)
    for side, mp in (("L", "l"), ("R", "r")):
        sfx = f".{side}"
        sign_x = 1.0 if side == "L" else -1.0

        sh_pb = pbones.get(f"shoulder{sfx}")
        ua_b = bones.get(f"upper_arm_fk{sfx}")
        fa_b = bones.get(f"forearm_fk{sfx}")
        ha_b = bones.get(f"hand_fk{sfx}")
        if sh_pb is not None:
            # 鎖骨はレスト姿勢同士で1:1対応するため、MHR の胸骨→肩方向差 (+33.6° 後ろ向き) の _align_rot を掛けない
            _apply_armature_delta_to_pbone(context, sh_pb, _soft_clavicle_delta(d_chest, D(f"{mp}_clavicle")))

        ua_pb = pbones.get(f"upper_arm_fk{sfx}")
        if ua_pb is not None:
            u_src = src_rest_dir(f"{mp}_uparm", f"{mp}_lowarm", Vector((sign_x, 0.0, -0.5)))
            u_tgt = _bone_rest_dir(ua_pb.bone, fa_b)
            _apply_armature_delta_to_pbone(context, ua_pb, D(f"{mp}_uparm") @ _align_rot(u_tgt, u_src))

        fa_pb = pbones.get(f"forearm_fk{sfx}")
        if fa_pb is not None:
            u_src = src_rest_dir(f"{mp}_lowarm", f"{mp}_wrist", Vector((sign_x, 0.0, -0.3)))
            u_tgt = _bone_rest_dir(fa_pb.bone, ha_b)
            _apply_armature_delta_to_pbone(context, fa_pb, D(f"{mp}_lowarm") @ _align_rot(u_tgt, u_src))

        ha_pb = pbones.get(f"hand_fk{sfx}")
        if ha_pb is not None:
            p_w, p_mid = src_pos(f"{mp}_wrist", False), src_pos(f"{mp}_middle1", False)
            p_idx, p_pnk = src_pos(f"{mp}_index1", False), src_pos(f"{mp}_pinky1", False)
            b_mid = bones.get(f"f_middle.01{sfx}")
            b_idx = bones.get(f"f_index.01{sfx}")
            b_pnk = bones.get(f"f_pinky.01{sfx}")
            if p_w and p_mid and p_idx and p_pnk and b_mid and b_idx and b_pnk:
                f_src = _frame_from_two_axes(p_mid - p_w, p_idx - p_pnk)
                f_tgt = _frame_from_two_axes(
                    b_mid.head_local - ha_pb.bone.head_local, b_idx.head_local - b_pnk.head_local
                )
                r_align_hand = f_src @ f_tgt.transposed()
            else:
                u_src = src_rest_dir(f"{mp}_wrist", f"{mp}_middle1", Vector((sign_x, 0.0, 0.0)))
                u_tgt = _bone_rest_dir(ha_pb.bone, b_mid)
                r_align_hand = _align_rot(u_tgt, u_src)
            _apply_armature_delta_to_pbone(context, ha_pb, D(f"{mp}_wrist") @ r_align_hand)

    # 左右脚 (FK)
    if not keep_lower_body:
        if use_natural_stand:
            r_stand_yaw = _extract_yaw_matrix(d_root_use)
            for sfx in (".L", ".R"):
                for bn in (f"thigh_fk{sfx}", f"shin_fk{sfx}", f"foot_fk{sfx}"):
                    _apply_armature_delta_to_pbone(context, pbones.get(bn), r_stand_yaw)
                if to_pb := pbones.get(f"toe_fk{sfx}"):
                    _zero_pbone_rotation(to_pb)
        else:
            for side, mp in (("L", "l"), ("R", "r")):
                sfx = f".{side}"
                th_pb, sh_pb = pbones.get(f"thigh_fk{sfx}"), pbones.get(f"shin_fk{sfx}")
                ft_pb, to_pb = pbones.get(f"foot_fk{sfx}"), pbones.get(f"toe_fk{sfx}")

                if th_pb is not None:
                    u_src = src_rest_dir(f"{mp}_upleg", f"{mp}_lowleg", Vector((0.0, 0.0, -1.0)))
                    u_tgt = _bone_rest_dir(th_pb.bone, sh_pb.bone if sh_pb else None)
                    _apply_armature_delta_to_pbone(context, th_pb, D(f"{mp}_upleg") @ _align_rot(u_tgt, u_src))

                if sh_pb is not None:
                    u_src = src_rest_dir(f"{mp}_lowleg", f"{mp}_foot", Vector((0.0, 0.0, -1.0)))
                    u_tgt = _bone_rest_dir(sh_pb.bone, ft_pb.bone if ft_pb else None)
                    _apply_armature_delta_to_pbone(context, sh_pb, D(f"{mp}_lowleg") @ _align_rot(u_tgt, u_src))

                if ft_pb is not None:
                    # 足首はレスト姿勢同士が床水平で対応するため、ヒール角度差の _align_rot を掛けない
                    foot_joint = f"{mp}_subtalar" if f"{mp}_subtalar" in delta_rots_raw else f"{mp}_foot"
                    _apply_armature_delta_to_pbone(context, ft_pb, D(foot_joint))

                if to_pb is not None:
                    _zero_pbone_rotation(to_pb)

    # 指 (SAM 3D Body Hand Decoder)
    keyed_fingers: List[bpy.types.PoseBone] = []
    if include_hands:
        for sfx in (".L", ".R"):
            for fp in ("thumb.01", "f_index.01", "f_middle.01", "f_ring.01", "f_pinky.01"):
                mpb = pbones.get(f"{fp}_master{sfx}")
                if mpb is not None:
                    _zero_pbone_rotation(mpb)
                    mpb.scale = Vector((1.0, 1.0, 1.0))
                    keyed_fingers.append(mpb)
        context.view_layer.update()

        for p_j, c_j, rb_name in MHR_FINGER_SPECS:
            fpb = pbones.get(rb_name)
            if fpb is None or p_j not in delta_rots_raw:
                continue
            u_src = src_rest_dir(p_j, c_j, Vector((1.0, 0.0, 0.0)))
            u_tgt = _bone_rest_dir(fpb.bone)
            _apply_armature_delta_to_pbone(context, fpb, D(p_j) @ _align_rot(u_tgt, u_src))
            keyed_fingers.append(fpb)

    # ステップ A: FK 状態のまま最下足を床 (root 基準の靴底高さ) に合わせる
    if not keep_lower_body and (use_natural_stand or ground_mode in ("SINGLE", "AUTO_BOTH")):
        _ground_fk_torso_to_floor(context, rig, floor_z=root_floor_z)

    # ステップ B: 接地済み FK 姿勢から対象四肢の IK コントローラへ厳密スナップ
    _snap_limbs_fk_to_ik(context, rig, snap_arms=True, snap_legs=(not keep_lower_body))

    # ステップ C: IK_FK 復帰 ＆ 腕の IK/FK モード適用 ＆ IK ポールターゲット有効化
    # 注意: 全身ボーンへキーを打つ前に keyframe_insert() を呼ぶと直後の view_layer.update() で
    # Action 既存キーへ未キーボーンが巻き戻るため、スイッチ系プロパティのキー打ちは末尾のキー挿入後に行う
    for pnm, val in saved_ik_fk.items():
        if pb := pbones.get(pnm):
            pb["IK_FK"] = val
    apply_arm_mode_to_rig(rig, arm_mode)
    _enable_ik_pole_vectors(
        rig,
        check_arms=(arm_mode != "FK"),
        check_legs=(not keep_lower_body),
    )
    rig.update_tag(refresh={"DATA"})
    context.view_layer.update()

    # ステップ D: 自動・両足接地 ＆ 接地靴底の床水平化（ナカワリ向けの確実な足裏接地）
    if not keep_lower_body:
        if use_natural_stand:
            _flatten_planted_feet_ik(context, rig, sides=(".L", ".R"), max_tilt_deg=45.0, floor_z=root_floor_z)
        elif ground_mode == "AUTO_BOTH":
            _apply_auto_both_feet_grounding(
                context, rig, max_gap_m=0.28 * root_scale, floor_z=root_floor_z, root_scale=root_scale
            )
            _flatten_planted_feet_ik(context, rig, sides=(".L", ".R"), max_tilt_deg=45.0, floor_z=root_floor_z)

    # カメラ生成用の最終姿勢メタ情報を書き出し（最終骨盤位置・重力整列回転・身長スケール）
    if camera_context_out is not None:
        context.view_layer.update()
        pel_pb = pbones.get("ORG-Pelvis") or pbones.get("torso")
        pelvis_final = pel_pb.head.copy() if pel_pb is not None else torso_origin_pos.copy()
        camera_context_out.clear()
        camera_context_out.update({
            "M_KB": M_KB,
            "R_cam_total": R_upper_yaw_align @ R_pose_origin @ R_world_fix,
            "scale_ratio": float(scale_ratio * root_scale),
            "pelvis_final_arm": pelvis_final,
        })

    # キーフレーム挿入
    key_count = 0
    if insert_keyframes:
        key_count += _keyframe_body_for_mode(
            rig,
            target_frame,
            arm_mode=arm_mode,
            include_torso=(not keep_lower_body),
            include_legs=(not keep_lower_body),
        )
        # 既存 Action に反対側腕ボーンや IK 補助ボーン (MCH-forearm_ik 等) の F-Curve がある場合は
        # スクラブ時に古いキーへ戻されて姿勢崩れ・捻じれが起きないよう現在値を同期キー打ちする
        act_now = rig.animation_data.action if rig.animation_data else None
        if act_now is not None:
            opp_arm_bones = ARM_IK_BONES if arm_mode == "FK" else ARM_FK_BONES
            opp_loc_set = {"hand_ik.L", "hand_ik.R", "upper_arm_ik_target.L", "upper_arm_ik_target.R"}
            opp_rot_skip = {"upper_arm_ik_target.L", "upper_arm_ik_target.R"}
            for bn in opp_arm_bones:
                if _has_bone_any_transform_fcurve(act_now, bn):
                    _keyframe_pbone(
                        pbones.get(bn),
                        target_frame,
                        loc=(bn in opp_loc_set),
                        rot=(bn not in opp_rot_skip),
                    )
            aux_ik_bones = (
                ("MCH-forearm_ik.L", "MCH-forearm_ik.R", "upper_arm_ik.L", "upper_arm_ik.R")
                if keep_lower_body
                else (
                    "MCH-forearm_ik.L", "MCH-forearm_ik.R", "upper_arm_ik.L", "upper_arm_ik.R",
                    "MCH-shin_ik.L", "MCH-shin_ik.R", "thigh_ik.L", "thigh_ik.R",
                )
            )
            for bn in aux_ik_bones:
                if _has_bone_rot_fcurve(act_now, bn):
                    _keyframe_pbone(pbones.get(bn), target_frame, loc=False, rot=True)
        for fpb in keyed_fingers:
            _keyframe_pbone(fpb, target_frame, loc=False, rot=True)
            key_count += 1
        # スイッチ系プロパティ (IK_FK / pole_vector) は全ボーンキー挿入後に同期キー打ちする
        if arm_mode != "KEEP":
            for sfx in (".L", ".R"):
                _keyframe_switch_prop_if_animated(rig, f"upper_arm_parent{sfx}", "IK_FK", target_frame)
        if arm_mode != "FK":
            for sfx in (".L", ".R"):
                _keyframe_switch_prop_if_animated(rig, f"upper_arm_parent{sfx}", "pole_vector", target_frame)
        if not keep_lower_body:
            for sfx in (".L", ".R"):
                _keyframe_switch_prop_if_animated(rig, f"thigh_parent{sfx}", "pole_vector", target_frame)

    return key_count


# ---------------------------------------------------------------------------
# 2. 選択キー範囲検出 & Kimodo 制約自動抽出
# ---------------------------------------------------------------------------

def detect_selected_key_range(rig: bpy.types.Object) -> Optional[Tuple[int, int, List[int]]]:
    if rig is None or not rig.animation_data or not rig.animation_data.action:
        return None
    action = rig.animation_data.action
    sel_frames: Set[int] = set()
    all_frames: Set[int] = set()
    for fc in action.fcurves:
        for kp in fc.keyframe_points:
            fr = int(round(kp.co.x))
            all_frames.add(fr)
            if kp.select_control_point:
                sel_frames.add(fr)
    if len(sel_frames) >= 2:
        f0, f1 = min(sel_frames), max(sel_frames)
        inner = sorted(f for f in all_frames if f0 <= f <= f1)
        return (f0, f1, inner)
    return None


def _classify_keyed_bones_at_frame(
    action: bpy.types.Action,
    frame: int,
    *,
    ignore_generated: bool = True,
) -> str:
    keyed_bones: Set[str] = set()
    for fc in action.fcurves:
        dp = fc.data_path
        if not dp.startswith('pose.bones["'):
            continue
        bname = dp.split('"')[1]
        if bname.startswith(FINGER_CONTROL_PREFIXES) or bname.endswith(("_master.L", "_master.R")):
            continue
        for kp in fc.keyframe_points:
            if ignore_generated and kp.type == "GENERATED":
                continue
            if abs(kp.co.x - frame) < 0.4:
                keyed_bones.add(bname)
                break
    if not keyed_bones:
        return ""
    if keyed_bones <= {"root", "torso"}:
        return "root2d"
    if keyed_bones <= {"hand_ik.L", "upper_arm_ik_target.L", "upper_arm_fk.L", "forearm_fk.L", "hand_fk.L"}:
        return "left-hand"
    if keyed_bones <= {"hand_ik.R", "upper_arm_ik_target.R", "upper_arm_fk.R", "forearm_fk.R", "hand_fk.R"}:
        return "right-hand"
    if keyed_bones <= {"foot_ik.L", "toe_ik.L", "thigh_ik_target.L", "thigh_fk.L", "shin_fk.L", "foot_fk.L", "toe_fk.L"}:
        return "left-foot"
    if keyed_bones <= {"foot_ik.R", "toe_ik.R", "thigh_ik_target.R", "thigh_fk.R", "shin_fk.R", "foot_fk.R", "toe_fk.R"}:
        return "right-foot"
    return "fullbody"


def parse_prompt_segments(
    prompt_text: str, start_frame: int, end_frame: int, scene_fps: float, kimodo_fps: float = 30.0
) -> Tuple[List[str], List[int]]:
    total_kf = max(2, int(round((end_frame - start_frame) * kimodo_fps / max(1.0, scene_fps))) + 1)
    raw = (prompt_text or "").strip()
    if not raw:
        return (["A person moves naturally."], [total_kf])

    parts = [p.strip() for p in raw.split("/") if p.strip()]
    if len(parts) <= 1:
        p0 = parts[0]
        if ":" in p0 and p0.split(":", 1)[0].strip().isdigit():
            p0 = p0.split(":", 1)[1].strip()
        return ([p0 or "A person moves naturally."], [total_kf])

    entries: List[Tuple[Optional[int], str]] = []
    for part in parts:
        if ":" in part:
            lhs, rhs = part.split(":", 1)
            if lhs.strip().isdigit():
                entries.append((int(lhs.strip()), rhs.strip()))
                continue
        entries.append((None, part))

    resolved: List[Tuple[int, str]] = []
    for idx, (f_mark, text) in enumerate(entries):
        if idx == 0:
            kf = 0
        elif f_mark is not None:
            kf = max(1, min(total_kf - 1, int(round((f_mark - start_frame) * kimodo_fps / max(1.0, scene_fps)))))
        else:
            kf = int(round(total_kf * idx / len(entries)))
        if resolved and kf <= resolved[-1][0]:
            kf = min(total_kf - 1, resolved[-1][0] + 1)
        resolved.append((kf, text or "A person moves naturally."))

    prompts, frames_list = [], []
    for i, (kf, text) in enumerate(resolved):
        next_kf = resolved[i + 1][0] if i + 1 < len(resolved) else total_kf
        prompts.append(text)
        frames_list.append(max(2, next_kf - kf))

    diff = total_kf - sum(frames_list)
    if diff != 0 and frames_list:
        frames_list[-1] = max(2, frames_list[-1] + diff)
    return (prompts, frames_list)


def _has_user_key_at_frame(action: Optional[bpy.types.Action], frame: int) -> bool:
    """指定フレームに AI 生成 (GENERATED) 以外のユーザーキーが存在するか判定する（root 含む、指除外）。"""
    if action is None:
        return False
    for fc in action.fcurves:
        dp = fc.data_path
        if not dp.startswith('pose.bones["'):
            continue
        bname = dp.split('"')[1]
        if bname.startswith(FINGER_CONTROL_PREFIXES) or bname.endswith(("_master.L", "_master.R")):
            continue
        for kp in fc.keyframe_points:
            if kp.type == "GENERATED":
                continue
            if abs(kp.co.x - frame) < 0.4:
                return True
    return False


def _has_user_body_key_at_frame(action: Optional[bpy.types.Action], frame: int) -> bool:
    """指定フレームに BODY_CONTROL_BONES の非 GENERATED ユーザーキーが存在するか判定する。"""
    if action is None:
        return False
    body_set = set(BODY_CONTROL_BONES)
    for fc in action.fcurves:
        dp = fc.data_path
        if not dp.startswith('pose.bones["'):
            continue
        if dp.split('"')[1] not in body_set:
            continue
        for kp in fc.keyframe_points:
            if kp.type == "GENERATED":
                continue
            if abs(kp.co.x - frame) < 0.4:
                return True
    return False


def _has_generated_body_key_in_range(
    action: Optional[bpy.types.Action], lo_excl: float, hi_incl: float
) -> bool:
    """(lo_excl, hi_incl] に GENERATED ボディキーが存在するか判定する。"""
    if action is None:
        return False
    body_set = set(BODY_CONTROL_BONES)
    for fc in action.fcurves:
        dp = fc.data_path
        if not dp.startswith('pose.bones["'):
            continue
        if dp.split('"')[1] not in body_set:
            continue
        for kp in fc.keyframe_points:
            if kp.type == "GENERATED" and lo_excl < kp.co.x <= hi_incl:
                return True
    return False


def _detect_moving_root_frames(
    context: bpy.types.Context,
    rig: bpy.types.Object,
    f_start: int,
    f_end: int,
    *,
    eps: float = 1e-5,
) -> Set[int]:
    """[f_start, f_end] 内で root ボーンが移動・回転・スケール変化しているフレーム集合を返す。

    root がアニメーションしている区間ではローカル座標が毎フレーム変化するため、
    key_step > 1 の間引きベイクによる非キーフレームでのベジェ補間足滑りを防ぐ目的で使用する。
    """
    moving: Set[int] = set()
    if f_end < f_start or rig.pose.bones.get("root") is None:
        return moving
    ad = rig.animation_data
    if ad is None:
        return moving

    has_nla = any(len(tr.strips) > 0 for tr in ad.nla_tracks) if ad.nla_tracks else False
    act = ad.action
    if not has_nla:
        if act is None:
            return moving
        root_fcs = [fc for fc in act.fcurves if fc.data_path.startswith('pose.bones["root"].')]
        if not root_fcs:
            return moving
        eval_cache: Dict[int, Tuple[float, ...]] = {}
        for fr in range(f_start - 1, f_end + 2):
            eval_cache[fr] = tuple(float(fc.evaluate(fr)) for fc in root_fcs)
        for fr in range(f_start, f_end + 1):
            cur_v = eval_cache[fr]
            prev_v = eval_cache[fr - 1]
            next_v = eval_cache[fr + 1]
            if any(abs(a - b) > eps for a, b in zip(cur_v, prev_v)) or any(
                abs(a - b) > eps for a, b in zip(cur_v, next_v)
            ):
                moving.add(fr)
        return moving

    # NLA ストリップ使用時は実フレーム評価で root 行列の変化を検出
    scene = context.scene
    saved_fr = scene.frame_current
    root_pb = rig.pose.bones["root"]
    mats: Dict[int, Matrix] = {}
    try:
        for fr in range(f_start - 1, f_end + 2):
            scene.frame_set(fr)
            context.view_layer.update()
            mats[fr] = root_pb.matrix.copy()
    finally:
        scene.frame_set(saved_fr)
        context.view_layer.update()

    for fr in range(f_start, f_end + 1):
        m_cur, m_prev, m_next = mats[fr], mats[fr - 1], mats[fr + 1]
        if (
            (m_cur.to_translation() - m_prev.to_translation()).length > eps
            or (m_cur.to_translation() - m_next.to_translation()).length > eps
            or m_cur.to_quaternion().rotation_difference(m_prev.to_quaternion()).angle > eps
            or m_cur.to_quaternion().rotation_difference(m_next.to_quaternion()).angle > eps
        ):
            moving.add(fr)
    return moving


def extract_soma_constraints_from_rig(
    context: bpy.types.Context,
    rig: bpy.types.Object,
    start_frame: int,
    end_frame: int,
    *,
    kimodo_fps: float = 30.0,
    constraint_mode: str = "USER_KEYS",
    merge_overlap: int = 0,
    merge_in: int = 0,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """RIG-* のキーフレームから Kimodo 制約 JSON と基準メタ情報を構築する。

    constraint_mode:
      - 'USER_KEYS'      : 開始 + 終了(ユーザーキーがある場合のみ) + 手打ち中間キー（GENERATED キーは除外）
      - 'ENDPOINTS_ONLY' : 開始 + 終了(ユーザーキーがある場合のみ)（内側キーは全無視）
      - 'START_ONLY'     : 開始フレームのみ制約（終了キーの有無に関わらず続き生成）
    merge_overlap:
      end_frame より後方に既存ユーザーボディキーがある場合、このフレーム数だけ先まで生成し
      [end_frame, end_frame + merge_overlap] を既存アニメーションへクロスフェード・マージする。
    merge_in:
      start_frame より前方に既存ユーザーボディキーがある場合、このフレーム数だけ前から生成し
      [max(0, start_frame - merge_in), start_frame] を既存アニメーションから生成モーションへ
      クロスフェード・マージして姿勢だけでなく速度（勢い）も引き継ぐ。
    """
    scene = context.scene
    scene_fps = float(scene.render.fps) / max(1e-6, float(scene.render.fps_base))

    M_KB = _detect_basis_kb(rig)
    M_BK = M_KB.transposed()
    bones = rig.data.bones
    org_map: Dict[str, Optional[bpy.types.Bone]] = {}
    align_to_soma: Dict[str, Matrix] = {}

    child_lookup = {
        "LeftArm": ("ORG-forearm.L",),
        "LeftForeArm": ("ORG-hand.L",),
        "LeftHand": ("ORG-f_middle.01.L",),
        "RightArm": ("ORG-forearm.R",),
        "RightForeArm": ("ORG-hand.R",),
        "RightHand": ("ORG-f_middle.01.R",),
    }

    # A-Pose ⇔ SOMA T-Pose のレスト角度差があるのは上腕・前腕・手首のみ。
    # 鎖骨 (Shoulder)・体幹 (Hips/Spine/Chest/Neck/Head)・脚・ヒール足首 (Foot) は、レスト姿勢同士が
    # 「自然な直立・リラックス肩・床水平接地」で対応するため、ボーン方向の強制 _align_rot を掛けない。
    for sname in SOMA_JOINT_ORDER:
        cands = SOMA_TO_ORG_BONE.get(sname, ())
        b = _pick_bone(rig, cands) if cands else None
        org_map[sname] = b
        if b is not None and sname in child_lookup and sname in SOMA_DEFAULT_REST_DIRS_YUP:
            child_b = _pick_bone(rig, child_lookup[sname])
            u_rig = _bone_rest_dir(b, child_b)
            u_soma = (M_KB @ Vector(SOMA_DEFAULT_REST_DIRS_YUP[sname])).normalized()
            align_to_soma[sname] = _align_rot(u_rig, u_soma)
        else:
            align_to_soma[sname] = Matrix.Identity(3)

    # 床 (レスト靴底最下点) から骨盤までの実高（root スケール反映）を SOMA の床→Hips 高 (1.008m) へ厳密対応させる
    pelvis_b = org_map.get("Hips")
    rest_floor_z = _get_rest_foot_floor_z(rig)

    action = rig.animation_data.action if rig.animation_data else None
    overlap_in = max(0, int(merge_in))
    cand_start = max(0, start_frame - overlap_in)
    eff_overlap_in = start_frame - cand_start
    has_merge_in_user_keys = False
    if eff_overlap_in > 0 and action is not None:
        body_set_chk = set(BODY_CONTROL_BONES)
        for fc in action.fcurves:
            dp = fc.data_path
            if not dp.startswith('pose.bones["') or dp.split('"')[1] not in body_set_chk:
                continue
            if any(
                kp.type != "GENERATED" and (cand_start - 0.1) <= kp.co.x < (start_frame - 0.1)
                for kp in fc.keyframe_points
            ):
                has_merge_in_user_keys = True
                break

    overlap = max(0, int(merge_overlap))
    has_overlap_user_keys = False
    if overlap > 0 and action is not None and constraint_mode != "START_ONLY":
        body_set_chk = set(BODY_CONTROL_BONES)
        for fc in action.fcurves:
            dp = fc.data_path
            if not dp.startswith('pose.bones["') or dp.split('"')[1] not in body_set_chk:
                continue
            if any(
                kp.type != "GENERATED" and (end_frame + 0.1) < kp.co.x <= (end_frame + overlap + 0.1)
                for kp in fc.keyframe_points
            ):
                has_overlap_user_keys = True
                break

    gen_start_frame = cand_start if has_merge_in_user_keys else start_frame
    gen_end_frame = (end_frame + overlap) if has_overlap_user_keys else end_frame
    total_kf = max(2, int(round((gen_end_frame - gen_start_frame) * kimodo_fps / scene_fps)) + 1)

    has_end_user_key = _has_user_key_at_frame(action, end_frame)
    use_end_constraint = (constraint_mode != "START_ONLY") and (has_end_user_key or has_overlap_user_keys)

    frame_types: Dict[int, str] = {}
    if has_merge_in_user_keys:
        # 前側オーバーラップ時は start_frame (境界) を固定せず、序盤アンカーのみ fullbody 制約として渡して速度・勢いを引き継ぐ
        frame_types[gen_start_frame] = "fullbody"
        if eff_overlap_in >= 6:
            frame_types[gen_start_frame + 2] = "fullbody"
        head_anchor = gen_start_frame + max(1, int(round(eff_overlap_in * 0.35)))
        if head_anchor < start_frame:
            frame_types[head_anchor] = "fullbody"
    else:
        frame_types[start_frame] = "fullbody"

    if use_end_constraint and has_end_user_key and not has_overlap_user_keys:
        frame_types[end_frame] = "fullbody"
    if has_overlap_user_keys:
        # オーバーラップ時は end_frame (境界) を固定せず、終盤アンカーのみ fullbody 制約として渡して自然合流させる
        tail_anchor = end_frame + max(1, int(round(overlap * 0.65)))
        frame_types[tail_anchor] = "fullbody"
        if overlap >= 10:
            frame_types[gen_end_frame - 3] = "fullbody"
        frame_types[gen_end_frame] = "fullbody"

    if action is not None and constraint_mode == "USER_KEYS":
        all_f: Set[int] = set()
        for fc in action.fcurves:
            for kp in fc.keyframe_points:
                if kp.type == "GENERATED":
                    continue
                fr = int(round(kp.co.x))
                if start_frame < fr < end_frame:
                    all_f.add(fr)
        for fr in sorted(all_f):
            ctype = _classify_keyed_bones_at_frame(action, fr, ignore_generated=True)
            if ctype:
                frame_types[fr] = ctype

    saved_frame = scene.frame_current
    tmp_clean_action: Optional[bpy.types.Action] = None
    meta: Dict[str, object] = {
        "scale_to_soma": 1.0, "rig_pelvis_h": 0.9, "root_scale": 1.0,
        "origin_arm_pos": [0.0, 0.0, 0.0], "floor_z": 0.0, "total_kf": total_kf,
        "canon_yaw_soma": 0.0, "has_end_constraint": bool(use_end_constraint),
        "merge_in_start_frame": int(gen_start_frame) if has_merge_in_user_keys else 0,
        "merge_in_end_frame": int(start_frame) if has_merge_in_user_keys else 0,
        "gen_start_frame": int(gen_start_frame),
        "merge_start_frame": int(end_frame) if has_overlap_user_keys else 0,
        "merge_end_frame": int(gen_end_frame) if has_overlap_user_keys else 0,
        "gen_end_frame": int(gen_end_frame),
    }

    try:
        # 上書き再生成時に (gen_start_frame, gen_end_frame] の前回 GENERATED ボディキーが
        # 終端・前後オーバーラップ領域へホールド混入しないよう一時複製 Action で評価する
        if action is not None and _has_generated_body_key_in_range(action, gen_start_frame + 0.1, gen_end_frame + 0.1):
            tmp_clean_action = action.copy()
            body_set = set(BODY_CONTROL_BONES)
            for fc in tmp_clean_action.fcurves:
                dp = fc.data_path
                if not dp.startswith('pose.bones["') or dp.split('"')[1] not in body_set:
                    continue
                rem = [
                    kp for kp in fc.keyframe_points
                    if kp.type == "GENERATED" and (gen_start_frame + 0.1) < kp.co.x <= (gen_end_frame + 0.1)
                ]
                for kp in reversed(rem):
                    fc.keyframe_points.remove(kp, fast=True)
                if rem:
                    fc.update()
            rig.animation_data.action = tmp_clean_action

        scene.frame_set(gen_start_frame)
        context.view_layer.update()
        root_pb = rig.pose.bones.get("root")
        if root_pb is not None:
            m_root_d = root_pb.matrix @ root_pb.bone.matrix_local.inverted()
            sv = m_root_d.to_scale()
            root_scale = max(1e-4, (abs(sv.x) + abs(sv.y) + abs(sv.z)) / 3.0)
            floor_z = float((m_root_d @ Vector((0.0, 0.0, rest_floor_z))).z)
        else:
            root_scale = 1.0
            floor_z = rest_floor_z

        rig_pelvis_h = max(0.2, ((pelvis_b.head_local.z - rest_floor_z) if pelvis_b is not None else 0.9) * root_scale)
        scale_to_soma = 1.008 / rig_pelvis_h
        meta["scale_to_soma"] = float(scale_to_soma)
        meta["rig_pelvis_h"] = float(rig_pelvis_h)
        meta["root_scale"] = float(root_scale)

        pb_hips = rig.pose.bones.get(pelvis_b.name) if pelvis_b else rig.pose.bones.get("torso")
        start_pelvis_arm = pb_hips.head.copy() if pb_hips else Vector((0.0, 0.0, rig_pelvis_h))

        # Kimodo の正面 (+Z) バイアス回避: 開始フレームのキャラクター向き (Yaw) を +Z へ正規化して推論し、適用時に戻す
        canon_yaw_soma = 0.0
        if pb_hips is not None:
            start_delta_hips = (
                pb_hips.matrix.to_3x3().normalized()
                @ pb_hips.bone.matrix_local.to_3x3().normalized().transposed()
            )
            g_hips_yup = M_BK @ start_delta_hips @ M_KB
            fwd_yup = g_hips_yup @ Vector((0.0, 0.0, 1.0))
            if math.hypot(fwd_yup.x, fwd_yup.z) > 1e-4:
                canon_yaw_soma = math.atan2(fwd_yup.x, fwd_yup.z)
        R_canon_yup = Matrix.Rotation(-canon_yaw_soma, 3, "Y")

        meta["origin_arm_pos"] = [float(start_pelvis_arm.x), float(start_pelvis_arm.y), float(start_pelvis_arm.z)]
        meta["floor_z"] = float(floor_z)
        meta["canon_yaw_soma"] = float(canon_yaw_soma)

        def to_soma_pos(p_arm: Vector) -> List[float]:
            rel = Vector((
                (p_arm.x - start_pelvis_arm.x) * scale_to_soma,
                (p_arm.y - start_pelvis_arm.y) * scale_to_soma,
                max(0.05, (p_arm.z - floor_z) * scale_to_soma),
            ))
            v = R_canon_yup @ (M_BK @ rel)
            return [float(v.x), float(v.y), float(v.z)]

        def sample_soma_local_rots() -> List[List[float]]:
            G_yup: Dict[str, Matrix] = {}
            for sname in SOMA_JOINT_ORDER:
                b = org_map.get(sname)
                pb = rig.pose.bones.get(b.name) if b is not None else None
                if pb is None:
                    G_yup[sname] = R_canon_yup.copy()
                    continue
                delta_rig = pb.matrix.to_3x3().normalized() @ pb.bone.matrix_local.to_3x3().normalized().transposed()
                G_yup[sname] = R_canon_yup @ (M_BK @ (delta_rig @ align_to_soma[sname].transposed()) @ M_KB)
            local_aa: List[List[float]] = []
            for idx, sname in enumerate(SOMA_JOINT_ORDER):
                pidx = SOMA_JOINT_PARENTS[idx]
                R_loc = G_yup[sname] if pidx < 0 else G_yup[SOMA_JOINT_ORDER[pidx]].transposed() @ G_yup[sname]
                local_aa.append(_rot3_to_axis_angle_list(R_loc))
            return local_aa

        grouped: Dict[str, List[int]] = {}
        for fr in sorted(frame_types.keys()):
            grouped.setdefault(frame_types[fr], []).append(fr)

        constraints_out: List[Dict[str, object]] = []
        for ctype, fr_list in grouped.items():
            kf_seen: Set[int] = set()
            frame_indices, smooth_root_2d, root_positions, local_joints_rot = [], [], [], []
            for fr in fr_list:
                kf = max(0, min(total_kf - 1, int(round((fr - gen_start_frame) * kimodo_fps / scene_fps))))
                if kf in kf_seen:
                    continue
                kf_seen.add(kf)
                scene.frame_set(fr)
                context.view_layer.update()
                p_hips = pb_hips.head.copy() if pb_hips else start_pelvis_arm
                pos3d = to_soma_pos(p_hips)
                frame_indices.append(kf)
                smooth_root_2d.append([pos3d[0], pos3d[2]])
                if ctype != "root2d":
                    root_positions.append(pos3d)
                    local_joints_rot.append(sample_soma_local_rots())
            if not frame_indices:
                continue
            block: Dict[str, object] = {
                "type": ctype, "frame_indices": frame_indices, "smooth_root_2d": smooth_root_2d,
            }
            if ctype != "root2d":
                block["root_positions"] = root_positions
                block["local_joints_rot"] = local_joints_rot
            constraints_out.append(block)
        meta["constraint_kfs"] = sorted({
            int(kf) for blk in constraints_out for kf in blk.get("frame_indices", [])  # type: ignore[union-attr]
        })
        return constraints_out, meta
    finally:
        if tmp_clean_action is not None:
            if rig.animation_data is not None:
                rig.animation_data.action = action
            bpy.data.actions.remove(tmp_clean_action)
        scene.frame_set(saved_frame)
        context.view_layer.update()


# ---------------------------------------------------------------------------
# 3. Kimodo 出力 (SOMA30 npz) -> RIG-* 範囲限定非破壊ベイク
# ---------------------------------------------------------------------------

def backup_rig_action_for_undo(rig: bpy.types.Object) -> str:
    if rig is None or not rig.animation_data or not rig.animation_data.action:
        return ""
    src = rig.animation_data.action
    bak = src.copy()
    bak.name = f"{src.name}_AIUndo"
    bak.use_fake_user = True
    return bak.name


def restore_rig_action_from_undo(rig: bpy.types.Object, backup_name: str) -> bool:
    if rig is None or not backup_name:
        return False
    bak = bpy.data.actions.get(backup_name)
    if bak is None:
        return False
    if rig.animation_data is None:
        rig.animation_data_create()
    restored = bak.copy()
    restored.name = backup_name.replace("_AIUndo", "")
    rig.animation_data.action = restored
    return True


def _slerp_rotmat(r0: Matrix, r1: Matrix, alpha: float) -> Matrix:
    if alpha <= 1e-6:
        return r0
    if alpha >= 1.0 - 1e-6:
        return r1
    return r0.to_quaternion().slerp(r1.to_quaternion(), alpha).to_matrix()


def _soma_foot_clearance_and_speed(
    ppos_all: np.ndarray,
    toe_idx: int,
    foot_idx: int,
    kimodo_fps: float,
    soma_toe_floor_y: float = 0.020,
    soma_foot_floor_y: float = 0.070,
) -> Tuple[np.ndarray, np.ndarray]:
    """SOMA 全フレームにおける片足の床クリアランス (m) と水平速度 (m/s) を返す。"""
    T = int(ppos_all.shape[0])
    clear = np.full(T, 1.0, dtype=np.float64)
    speed = np.full(T, 9.9, dtype=np.float64)
    fps = max(1.0, float(kimodo_fps))

    for j_idx, base_y in ((toe_idx, soma_toe_floor_y), (foot_idx, soma_foot_floor_y)):
        if j_idx < 0:
            continue
        pos = ppos_all[:, j_idx, :].astype(np.float64)
        c = pos[:, 1] - base_y
        clear = np.minimum(clear, c)

        # 中心差分（端点は片側差分）で水平 XZ 速度 (m/s) を算出
        v_xz = np.zeros(T, dtype=np.float64)
        if T >= 2:
            d_fwd = pos[1:, [0, 2]] - pos[:-1, [0, 2]]
            s_fwd = np.linalg.norm(d_fwd, axis=1) * fps
            v_xz[0] = s_fwd[0]
            v_xz[-1] = s_fwd[-1]
            if T >= 3:
                d_cen = pos[2:, [0, 2]] - pos[:-2, [0, 2]]
                v_xz[1:-1] = np.linalg.norm(d_cen, axis=1) * (0.5 * fps)
        speed = np.minimum(speed, v_xz)

    return clear, speed


def _soma_joint_vel_xz(ppos_all: np.ndarray, j_idx: int, kimodo_fps: float) -> np.ndarray:
    """SOMA 関節の水平 XZ 速度ベクトル (T, 2) [m/s] を返す。"""
    T = int(ppos_all.shape[0])
    vel = np.zeros((T, 2), dtype=np.float64)
    if j_idx < 0 or T < 2:
        return vel
    fps = max(1.0, float(kimodo_fps))
    xz = ppos_all[:, j_idx, [0, 2]].astype(np.float64)
    vel[0] = (xz[1] - xz[0]) * fps
    vel[-1] = (xz[-1] - xz[-2]) * fps
    if T >= 3:
        vel[1:-1] = (xz[2:] - xz[:-2]) * (0.5 * fps)
    return vel


def _soma_foot_center_xz(
    ppos_all: np.ndarray, foot_idx: int, toe_idx: int, fallback_idx: int
) -> np.ndarray:
    """片足の接地中心（Foot と ToeBase の中点）の水平 XZ 座標列 (T, 2) を返す。"""
    if foot_idx >= 0 and toe_idx >= 0:
        return 0.5 * (
            ppos_all[:, foot_idx, [0, 2]].astype(np.float64)
            + ppos_all[:, toe_idx, [0, 2]].astype(np.float64)
        )
    ref = foot_idx if foot_idx >= 0 else (toe_idx if toe_idx >= 0 else fallback_idx)
    return ppos_all[:, ref, [0, 2]].astype(np.float64)


def _compute_soma_stationary_root_shifts(
    ppos_all: np.ndarray,
    hips_idx: int,
    l_toe_idx: int,
    r_toe_idx: int,
    l_foot_idx: int,
    r_foot_idx: int,
    kimodo_fps: float,
    constraint_kfs: Sequence[int],
    *,
    has_end_constraint: bool = True,
    soma_toe_floor_y: float = 0.020,
    soma_foot_floor_y: float = 0.070,
) -> np.ndarray:
    """立位停止中および両足接地での平行スライド（非線形な行き過ぎ＋引き戻し含む）を検出し、移動区間へ C1 連続で滑らかに吸収する。"""
    T = int(ppos_all.shape[0])
    shift = np.zeros((T, 3), dtype=np.float64)
    if T < 12 or hips_idx < 0:
        return shift

    cl, vl = _soma_foot_clearance_and_speed(
        ppos_all, l_toe_idx, l_foot_idx, kimodo_fps, soma_toe_floor_y, soma_foot_floor_y
    )
    cr, vr = _soma_foot_clearance_and_speed(
        ppos_all, r_toe_idx, r_foot_idx, kimodo_fps, soma_toe_floor_y, soma_foot_floor_y
    )

    # 両足接地中の「低速静止」または「両足＋腰が一体で平行滑り（ムーンウォーク/引き戻し）」を検出
    l_ref = l_foot_idx if l_foot_idx >= 0 else l_toe_idx
    r_ref = r_foot_idx if r_foot_idx >= 0 else r_toe_idx
    v_l = _soma_joint_vel_xz(ppos_all, l_ref, kimodo_fps)
    v_r = _soma_joint_vel_xz(ppos_all, r_ref, kimodo_fps)
    v_h = _soma_joint_vel_xz(ppos_all, hips_idx, kimodo_fps)
    rel_lr = np.linalg.norm(v_l - v_r, axis=1)
    rel_fh = np.linalg.norm(0.5 * (v_l + v_r) - v_h, axis=1)

    both_planted = (cl <= 0.042) & (cr <= 0.042)
    low_speed = (vl <= 0.28) & (vr <= 0.28)
    rigid_slide = (rel_lr <= 0.22) & (rel_fh <= 0.25)
    both_still = both_planted & (low_speed | rigid_slide)

    # 1〜2フレームの孤立ギャップを埋める (morphological closing)
    if T >= 3:
        closed = both_still.copy()
        for t in range(1, T - 1):
            if (not closed[t]) and closed[t - 1] and closed[t + 1]:
                closed[t] = True
        for t in range(1, T - 2):
            if (
                (not closed[t]) and (not closed[t + 1])
                and closed[t - 1] and closed[t + 2]
                and cl[t] <= 0.048 and cr[t] <= 0.048
                and cl[t + 1] <= 0.048 and cr[t + 1] <= 0.048
            ):
                closed[t] = True
                closed[t + 1] = True
        both_still = closed

    hips_xz = ppos_all[:, hips_idx, [0, 2]].astype(np.float64)
    feet_mid_xz = 0.5 * (
        _soma_foot_center_xz(ppos_all, l_foot_idx, l_toe_idx, hips_idx)
        + _soma_foot_center_xz(ppos_all, r_foot_idx, r_toe_idx, hips_idx)
    )
    pins = sorted({int(k) for k in constraint_kfs if 0 <= int(k) < T})

    # 1) 終端に接続する立位静止／スライド区間の非線形足ドリフト除去（両足上の自然な腰の揺れは維持）
    handled_full_still = False
    if has_end_constraint and both_still[T - 1]:
        t_stop = T - 1
        while t_stop > 0 and both_still[t_stop - 1]:
            t_stop -= 1
        still_len = (T - 1) - t_stop
        if still_len >= 6 and t_stop >= 4:
            prev_pin = max((k for k in pins if k < t_stop), default=0)
            move_len = t_stop - prev_pin
            foot_curve_drift = feet_mid_xz[T - 1] - feet_mid_xz[t_stop:T]
            max_drift = float(np.max(np.linalg.norm(foot_curve_drift, axis=1)))
            if move_len >= 4 and 0.008 <= max_drift <= 3.50:
                d_stop = foot_curve_drift[0]
                k_vel = min(T - 1, t_stop + 4)
                v_end = (foot_curve_drift[k_vel - t_stop] - d_stop) / float(max(1, k_vel - t_stop))
                mv = np.clip(float(move_len) * v_end, -1.5 * np.abs(d_stop), 1.5 * np.abs(d_stop))
                # 移動区間 [prev_pin, t_stop) へ C1 エルミート曲線で滑らかに配分
                for t in range(prev_pin, t_stop):
                    u = (t - prev_pin) / float(move_len)
                    h01 = u * u * (3.0 - 2.0 * u)
                    h11 = u * u * (u - 1.0)
                    val = d_stop * h01 + mv * h11
                    shift[t, 0] += val[0]
                    shift[t, 2] += val[1]
                # 静止／スライド区間 [t_stop, T-1] から両足中点の非線形スライド曲線を完全除去
                for t in range(t_stop, T):
                    d_t = foot_curve_drift[t - t_stop]
                    shift[t, 0] += d_t[0]
                    shift[t, 2] += d_t[1]
        elif t_stop == 0 and still_len >= 6:
            # 全区間が立位静止の場合: 両端 (t=0, t=T-1) を完全固定したまま中間の足中点ドリフトのみ除去
            end_diff = float(np.linalg.norm(feet_mid_xz[T - 1] - feet_mid_xz[0]))
            if end_diff <= 0.06:
                handled_full_still = True
                for t in range(1, T - 1):
                    u = t / float(T - 1)
                    ref_xz = (1.0 - u) * feet_mid_xz[0] + u * feet_mid_xz[T - 1]
                    d_t = ref_xz - feet_mid_xz[t]
                    if float(np.linalg.norm(d_t)) <= 1.0:
                        shift[t, 0] += d_t[0]
                        shift[t, 2] += d_t[1]

    # 2) 始端から始まる立位静止／スライド区間の非線形足ドリフト除去
    if both_still[0] and not handled_full_still:
        t_start_end = 0
        while t_start_end < T - 1 and both_still[t_start_end + 1]:
            t_start_end += 1
        still_len = t_start_end
        if still_len >= 6 and t_start_end <= T - 5:
            next_pin = min((k for k in pins if k > t_start_end), default=T - 1)
            move_len = next_pin - t_start_end
            foot_curve_drift_s = feet_mid_xz[0] - feet_mid_xz[0 : t_start_end + 1]
            max_drift_s = float(np.max(np.linalg.norm(foot_curve_drift_s, axis=1)))
            if move_len >= 4 and 0.008 <= max_drift_s <= 3.50:
                d_start_end = foot_curve_drift_s[-1]
                k_vel_s = max(0, t_start_end - 4)
                v_start = (d_start_end - foot_curve_drift_s[k_vel_s]) / float(max(1, t_start_end - k_vel_s))
                mv_s = np.clip(float(move_len) * v_start, -1.5 * np.abs(d_start_end), 1.5 * np.abs(d_start_end))
                for t in range(0, t_start_end + 1):
                    d_t = foot_curve_drift_s[t]
                    shift[t, 0] += d_t[0]
                    shift[t, 2] += d_t[1]
                for t in range(t_start_end + 1, next_pin + 1):
                    u = (t - t_start_end) / float(move_len)
                    h01 = u * u * (3.0 - 2.0 * u)
                    h10 = u * (1.0 - u) * (1.0 - u)
                    val = d_start_end * (1.0 - h01) + mv_s * h10
                    shift[t, 0] += val[0]
                    shift[t, 2] += val[1]

    # 3) ブレーキ時などの 2〜4F 高周波ジッター（前後ガタつき）を端点・制約ピン不変のまま平滑化
    # 等速移動 (直線) に対する歪みは 0、急反転ジッターのみ減衰する
    if T >= 5:
        pin_set = {0}
        if has_end_constraint:
            pin_set.add(T - 1)
        pin_set.update(pins)
        base_xz = hips_xz + shift[:, [0, 2]]
        sm = base_xz.copy()
        for _ in range(2):
            nxt = sm.copy()
            for t in range(1, T - 1):
                if t in pin_set:
                    continue
                nxt[t] = 0.25 * sm[t - 1] + 0.50 * sm[t] + 0.25 * sm[t + 1]
            sm = nxt
        delta_sm = sm - base_xz
        shift[:, 0] += delta_sm[:, 0]
        shift[:, 2] += delta_sm[:, 1]

    return shift


def _detect_foot_lock_segments(
    ppos_all: np.ndarray,
    toe_idx: int,
    foot_idx: int,
    write_kfs: Sequence[float],
    kimodo_fps: float,
    *,
    soma_toe_floor_y: float = 0.020,
    soma_foot_floor_y: float = 0.070,
) -> List[Tuple[int, int]]:
    """write_frames インデックス空間で片足が接地・低速な連続ロック区間 [(i0, i1), ...] を検出する。"""
    n_w = len(write_kfs)
    if n_w < 2 or (toe_idx < 0 and foot_idx < 0):
        return []

    T = int(ppos_all.shape[0])
    clear, speed = _soma_foot_clearance_and_speed(
        ppos_all, toe_idx, foot_idx, kimodo_fps, soma_toe_floor_y, soma_foot_floor_y
    )
    planted = [False] * n_w
    clears_w = [1.0] * n_w
    for wi, kf in enumerate(write_kfs):
        k = max(0, min(T - 1, int(round(kf))))
        clears_w[wi] = float(clear[k])
        planted[wi] = bool(clear[k] <= 0.035 and speed[k] <= 0.30)

    # 1〜2ステップの一時的なロック抜け（接地中の微小速度スパイク）を埋める
    closed = list(planted)
    for i in range(1, n_w - 1):
        if (not closed[i]) and closed[i - 1] and closed[i + 1] and clears_w[i] <= 0.038:
            closed[i] = True
    for i in range(1, n_w - 2):
        if (
            (not closed[i]) and (not closed[i + 1])
            and closed[i - 1] and closed[i + 2]
            and clears_w[i] <= 0.038 and clears_w[i + 1] <= 0.038
        ):
            closed[i] = True
            closed[i + 1] = True

    # 1ステップ孤立ノイズ除去
    cleaned = list(closed)
    for i in range(1, n_w - 1):
        if closed[i] and (not closed[i - 1]) and (not closed[i + 1]):
            cleaned[i] = False

    segs: List[Tuple[int, int]] = []
    i = 0
    while i < n_w:
        if not cleaned[i]:
            i += 1
            continue
        j = i
        while j + 1 < n_w and cleaned[j + 1]:
            j += 1
        if j > i:
            segs.append((i, j))
        i = j + 1
    return segs


def _apply_foot_ik_xy_lock(
    context: bpy.types.Context,
    rig: bpy.types.Object,
    sfx: str,
    target_xy_arm: Vector,
    *,
    max_reach_ratio: float = 0.998,
    allow_torso_drop: bool = True,
) -> Vector:
    """foot_ik{sfx} のアーマチュア空間 XY を target_xy_arm へ固定する（直立時の最小 torso 沈み込み＋伸び切り防止付き）。"""
    pbones = rig.pose.bones
    bones = rig.data.bones
    ft_ik = pbones.get(f"foot_ik{sfx}")
    th_b = bones.get(f"thigh_fk{sfx}")
    sh_b = bones.get(f"shin_fk{sfx}")
    ft_b = bones.get(f"foot_fk{sfx}")
    th_pb = pbones.get(f"ORG-thigh{sfx}") or pbones.get(f"thigh_ik{sfx}")
    if ft_ik is None:
        return Vector((0.0, 0.0, 0.0))

    cur_pos = ft_ik.matrix.to_translation()
    want_delta = Vector((target_xy_arm.x - cur_pos.x, target_xy_arm.y - cur_pos.y, 0.0))
    if want_delta.length < 1e-5:
        return Vector((0.0, 0.0, 0.0))

    if th_b and sh_b and ft_b and th_pb:
        root_pb = pbones.get("root")
        root_scale = 1.0
        if root_pb is not None:
            sv = (root_pb.matrix @ root_pb.bone.matrix_local.inverted()).to_scale()
            root_scale = max(1e-4, (abs(sv.x) + abs(sv.y) + abs(sv.z)) / 3.0)
        leg_len = ((sh_b.head_local - th_b.head_local).length + (ft_b.head_local - sh_b.head_local).length) * root_scale
        hip_pos = th_pb.head.copy()
        cur_dist = (cur_pos - hip_pos).length
        max_reach = max(leg_len * max_reach_ratio, cur_dist)
        cand_pos = cur_pos + want_delta
        if (cand_pos - hip_pos).length > max_reach:
            # 直立立位では膝がほぼ伸び切っているため、腰が水平に 2〜3cm 揺れるだけで距離が数ミリ超過し、
            # 水平クランプのみだとピタゴラス拡大で足が数センチ滑ってしまう。
            # 数ミリ〜3.5cm 以内の微小なリーチ不足であれば torso を最小量だけ下げて足を 100% 厳密ロックする。
            torso_pb = pbones.get("torso")
            if allow_torso_drop and torso_pb is not None and (hip_pos.z - cand_pos.z) > 0.15 * root_scale:
                horiz_sq = (cand_pos.x - hip_pos.x) ** 2 + (cand_pos.y - hip_pos.y) ** 2
                if horiz_sq < max_reach * max_reach:
                    req_dz = math.sqrt(max(0.0, max_reach * max_reach - horiz_sq))
                    need_drop = (hip_pos.z - cand_pos.z) - req_dz + 1e-4
                    if 0.0 < need_drop <= 0.035 * root_scale:
                        _translate_pbone_arm(context, torso_pb, Vector((0.0, 0.0, -need_drop)))
                        context.view_layer.update()
                        cur_pos = ft_ik.matrix.to_translation()
                        want_delta = Vector((target_xy_arm.x - cur_pos.x, target_xy_arm.y - cur_pos.y, 0.0))
                        cand_pos = cur_pos + want_delta
                        hip_pos = th_pb.head.copy()

        if (cand_pos - hip_pos).length > max_reach:
            # 大股等で torso 調整範囲を超える分のみ線分二分探索で安全クランプ
            lo, hi = 0.0, 1.0
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                if ((cur_pos + want_delta * mid) - hip_pos).length <= max_reach:
                    lo = mid
                else:
                    hi = mid
            want_delta = want_delta * lo

    if want_delta.length >= 1e-5:
        _translate_pbone_arm(context, ft_ik, want_delta)
        context.view_layer.update()
    return want_delta


def _soft_limit_foot_plantarflexion(
    d_foot: Matrix,
    d_shin: Matrix,
    u_foot_rest: Optional[Vector],
) -> Matrix:
    """ハイヒール等の急角度レスト足首がジャンプ底屈で真下 (90°) を超えて後方へ裏返るのを滑らかに防ぐ。

    立位・しゃがみ・通常の歩行接地（レスト角 + 6° 以下、または 62° 以下）では完全無変更（恒等変換）とし、
    それを超える強い底屈のみ tanh ソフトニーで最大 76°〜80° 手前へ滑らかに漸近させる。
    """
    if u_foot_rest is None or u_foot_rest.length < 1e-4:
        return d_foot
    horiz_rest = math.hypot(u_foot_rest.x, u_foot_rest.y)
    if horiz_rest < 1e-4:
        return d_foot

    rest_pitch = math.atan2(-u_foot_rest.z, horiz_rest)
    if rest_pitch <= math.radians(5.0):
        return d_foot

    knee_rad = max(rest_pitch + math.radians(6.0), math.radians(62.0))
    limit_rad = min(math.radians(80.0), max(rest_pitch + math.radians(18.0), math.radians(76.0)))
    if knee_rad >= limit_rad - 1e-3:
        knee_rad = limit_rad - math.radians(4.0)

    fwd_rest_xy = Vector((u_foot_rest.x, u_foot_rest.y, 0.0)).normalized()
    u_posed = (d_foot @ u_foot_rest).normalized()

    s_cand = d_shin @ fwd_rest_xy
    s_xy = Vector((s_cand.x, s_cand.y, 0.0))
    f_cand = d_foot @ fwd_rest_xy
    f_xy = Vector((f_cand.x, f_cand.y, 0.0))
    if f_xy.length >= 0.20 and (s_xy.length < 1e-4 or f_xy.dot(s_xy) > 0.0):
        fwd_cur_xy = f_xy.normalized()
    elif s_xy.length >= 1e-4:
        fwd_cur_xy = s_xy.normalized()
    else:
        return d_foot

    up_axis = Vector((0.0, 0.0, 1.0))
    side_axis = up_axis.cross(fwd_cur_xy)
    if side_axis.length < 1e-5:
        return d_foot
    side_axis.normalize()

    c_fwd = u_posed.dot(fwd_cur_xy)
    c_side = u_posed.dot(side_axis)
    c_up = u_posed.z
    r_sag = math.hypot(c_fwd, c_up)
    if r_sag < 1e-4 or c_up >= 0.0:
        return d_foot

    cur_pitch = math.atan2(-c_up, c_fwd)
    if cur_pitch <= knee_rad:
        return d_foot

    span = max(1e-4, limit_rad - knee_rad)
    new_pitch = knee_rad + span * math.tanh((cur_pitch - knee_rad) / span)
    new_c_fwd = r_sag * math.cos(new_pitch)
    new_c_up = -r_sag * math.sin(new_pitch)
    u_target = fwd_cur_xy * new_c_fwd + side_axis * c_side + up_axis * new_c_up
    if u_target.length < 1e-5:
        return d_foot
    u_target.normalize()
    r_fix = u_posed.rotation_difference(u_target).to_matrix()
    return r_fix @ d_foot


def apply_kimodo_npz_to_rig(
    context: bpy.types.Context,
    rig: bpy.types.Object,
    npz_path: str,
    start_frame: int,
    end_frame: int,
    meta: Dict[str, object],
    *,
    arm_mode: str = "KEEP",
    preserve_endpoints: bool = True,
    preserve_user_inner_tags: bool = True,
    foot_lock: bool = True,
    key_step: int = 1,
    boundary_smooth: int = 6,
) -> int:
    scene = context.scene
    scene_fps = float(scene.render.fps) / max(1e-6, float(scene.render.fps_base))

    data = np.load(npz_path, allow_pickle=False)
    grot_all = data["global_rot_mats"]
    ppos_all = data["posed_joints"]
    neutral_all = data["neutral_joints"]
    names_arr = [str(x) for x in data["joint_names"]]
    kimodo_fps = float(data["fps"][0]) if "fps" in data else 30.0
    num_kf = int(grot_all.shape[0])
    idx_by_name = {n: i for i, n in enumerate(names_arr)}

    M_KB = _detect_basis_kb(rig)
    M_BK = M_KB.transposed()
    pbones = rig.pose.bones
    bones = rig.data.bones

    scale_to_soma = float(meta.get("scale_to_soma", 1.0))
    inv_scale = 1.0 / max(1e-4, scale_to_soma)
    orig_arm = Vector(meta.get("origin_arm_pos", [0.0, 0.0, 0.9]))
    floor_z = float(meta.get("floor_z", _get_rest_foot_floor_z(rig)))
    canon_yaw_soma = float(meta.get("canon_yaw_soma", 0.0))
    R_uncanon_yup = Matrix.Rotation(canon_yaw_soma, 3, "Y")

    def soma_rest_dir_arm(p_nm: str, c_nm: str, fallback_yup: Tuple[float, float, float]) -> Vector:
        pi, ci = idx_by_name.get(p_nm), idx_by_name.get(c_nm)
        if pi is not None and ci is not None:
            v = neutral_all[ci] - neutral_all[pi]
            if np.linalg.norm(v) > 1e-5:
                return (M_KB @ Vector((float(v[0]), float(v[1]), float(v[2])))).normalized()
        return (M_KB @ Vector(fallback_yup)).normalized()

    # A-Pose ⇔ SOMA T-Pose 補正は上腕・前腕・手首のみ（鎖骨・脚・ヒール足首・体幹はレスト基準を維持）
    align_cache: Dict[str, Matrix] = {}
    for rig_bn, s_p, s_c, rig_child, fb in (
        ("upper_arm_fk.L", "LeftArm", "LeftForeArm", "forearm_fk.L", (1, 0, 0)),
        ("forearm_fk.L", "LeftForeArm", "LeftHand", "hand_fk.L", (1, 0, 0)),
        ("hand_fk.L", "LeftHand", "LeftHandMiddleEnd", "f_middle.01.L", (1, 0, 0)),
        ("upper_arm_fk.R", "RightArm", "RightForeArm", "forearm_fk.R", (-1, 0, 0)),
        ("forearm_fk.R", "RightForeArm", "RightHand", "hand_fk.R", (-1, 0, 0)),
        ("hand_fk.R", "RightHand", "RightHandMiddleEnd", "f_middle.01.R", (-1, 0, 0)),
    ):
        b = bones.get(rig_bn)
        if b is not None:
            align_cache[rig_bn] = _align_rot(_bone_rest_dir(b, bones.get(rig_child)), soma_rest_dir_arm(s_p, s_c, fb))

    foot_rest_dirs: Dict[str, Optional[Vector]] = {}
    for sfx in (".L", ".R"):
        ft_b = bones.get(f"foot_fk{sfx}") or _pick_bone(rig, (f"ORG-foot{sfx}",))
        to_b = bones.get(f"toe_fk{sfx}") or _pick_bone(rig, (f"ORG-toe_ik{sfx}", f"ORG-toe{sfx}"))
        if ft_b is not None and to_b is not None:
            v_ft = to_b.head_local - ft_b.head_local
            foot_rest_dirs[sfx] = v_ft.normalized() if v_ft.length > 1e-4 else None
        else:
            foot_rest_dirs[sfx] = None

    hips_idx = idx_by_name.get("Hips", 0)
    l_toe_idx = idx_by_name.get("LeftToeBase", -1)
    r_toe_idx = idx_by_name.get("RightToeBase", -1)
    l_foot_idx = idx_by_name.get("LeftFoot", -1)
    r_foot_idx = idx_by_name.get("RightFoot", -1)
    soma_toe_floor_y = 0.020   # SOMA 標準歩行時の接地 ToeBase 高さ (m)
    soma_foot_floor_y = 0.070  # SOMA 標準歩行時の接地 Foot(足首) 高さ (m)

    k0_hips_arm = (M_KB @ (R_uncanon_yup @ Vector([float(x) for x in ppos_all[0, hips_idx]]))) * inv_scale
    torso_pb = pbones.get("torso")
    hips_pb = pbones.get("hips")
    chest_pb = pbones.get("chest")
    pelvis_b = _pick_bone(rig, ("ORG-Pelvis", "ORG-spine", "torso"))
    root_scale_meta = max(1e-4, float(meta.get("root_scale", 1.0)))
    torso_rest_offset = (
        ((torso_pb.bone.head_local - pelvis_b.head_local) * root_scale_meta)
        if (torso_pb and pelvis_b)
        else Vector((0, 0, 0))
    )

    action = rig.animation_data.action if rig.animation_data else None
    has_end_constraint = bool(meta.get("has_end_constraint", True))

    merge_in_start = int(meta.get("merge_in_start_frame", 0) or 0)
    merge_in_end = int(meta.get("merge_in_end_frame", 0) or 0)
    use_merge_in = bool(merge_in_end > merge_in_start and merge_in_end <= start_frame)
    effective_start = merge_in_start if use_merge_in else start_frame

    merge_start = int(meta.get("merge_start_frame", 0) or 0)
    merge_end = int(meta.get("merge_end_frame", 0) or 0)
    use_merge = bool(merge_start >= start_frame and merge_end > merge_start)
    effective_end = merge_end if use_merge else end_frame

    has_start_body_key = _has_user_body_key_at_frame(action, effective_start)
    has_end_body_key = _has_user_body_key_at_frame(action, effective_end)
    keep_start_body = bool(preserve_endpoints and has_start_body_key and effective_end - effective_start >= 2)
    keep_end_body = bool(preserve_endpoints and has_end_constraint and has_end_body_key and effective_end - effective_start >= 2)

    f_write_start = (effective_start + 1) if keep_start_body else effective_start
    f_write_end = (effective_end - 1) if keep_end_body else effective_end
    step = max(1, int(key_step))
    target_bones, _use_arm_fk = _resolve_body_target_bones(rig, arm_mode=arm_mode)

    saved_ik_fk: Dict[str, float] = {}
    for pnm in ("upper_arm_parent.L", "upper_arm_parent.R", "thigh_parent.L", "thigh_parent.R"):
        pb = pbones.get(pnm)
        if pb is not None and "IK_FK" in pb:
            saved_ik_fk[pnm] = float(pb["IK_FK"])

    saved_frame = scene.frame_current
    frames_written = 0

    try:
        # 前回 AI 生成 (GENERATED) キーが再サンプル時に残らないよう先に掃除し、
        # 空になった F-Curve を削除・残像ポーズをリセットする
        if action is not None and _has_generated_body_key_in_range(action, effective_start - 0.1, effective_end + 0.1):
            body_set = set(BODY_CONTROL_BONES)
            cleared_bones: Set[str] = set()
            empty_fcs: List[bpy.types.FCurve] = []
            for fc in list(action.fcurves):
                dp = fc.data_path
                if not dp.startswith('pose.bones["'):
                    continue
                bname = dp.split('"')[1]
                if bname not in body_set:
                    continue
                rem_gen = [
                    kp for kp in fc.keyframe_points
                    if kp.type == "GENERATED" and (effective_start - 0.1) <= kp.co.x <= (effective_end + 0.1)
                ]
                for kp in reversed(rem_gen):
                    fc.keyframe_points.remove(kp, fast=True)
                if rem_gen:
                    fc.update()
                    cleared_bones.add(bname)
                if len(fc.keyframe_points) == 0:
                    empty_fcs.append(fc)
            for fc in empty_fcs:
                action.fcurves.remove(fc)
            for bname in cleared_bones:
                if (
                    not _has_bone_key_at_or_before(action, bname, 1e6, ignore_generated=False)
                    and (pb := pbones.get(bname)) is not None
                ):
                    _zero_pbone_rotation(pb)
                    pb.location = Vector((0.0, 0.0, 0.0))

        # 前後マージ区間の元ポーズ・未キーボーン (chest/hips等) の端点アンカー・foot_ik XY を削除前に記録する
        orig_merge_in_poses: Dict[int, Dict[str, Tuple[Vector, str, object]]] = {}
        if use_merge_in:
            for fr in range(effective_start, merge_in_end + 1):
                scene.frame_set(fr)
                context.view_layer.update()
                pdict_in: Dict[str, Tuple[Vector, str, object]] = {}
                for bn in target_bones:
                    if pb := pbones.get(bn):
                        pdict_in[bn] = _capture_pbone_local_pose(pb)
                orig_merge_in_poses[fr] = pdict_in

        orig_merge_poses: Dict[int, Dict[str, Tuple[Vector, str, object]]] = {}
        if use_merge:
            for fr in range(merge_start, effective_end + 1):
                scene.frame_set(fr)
                context.view_layer.update()
                pdict: Dict[str, Tuple[Vector, str, object]] = {}
                for bn in target_bones:
                    if pb := pbones.get(bn):
                        pdict[bn] = _capture_pbone_local_pose(pb)
                orig_merge_poses[fr] = pdict

        has_leading_body_keys = has_start_body_key or any(
            _has_bone_key_at_or_before(action, bn, effective_start, ignore_generated=True)
            for bn in BODY_CONTROL_BONES
        )
        start_anchor_poses: Dict[str, Tuple[Vector, str, object]] = {}
        if (preserve_endpoints or use_merge_in) and has_leading_body_keys:
            scene.frame_set(effective_start)
            context.view_layer.update()
            for bn in target_bones:
                if not _has_bone_key_at_or_before(action, bn, effective_start, ignore_generated=True):
                    if pb := pbones.get(bn):
                        start_anchor_poses[bn] = _capture_pbone_local_pose(pb)

        has_trailing_body_keys = has_end_body_key or any(
            _has_bone_key_at_or_after(action, bn, effective_end, ignore_generated=True)
            for bn in BODY_CONTROL_BONES
        )
        end_anchor_poses: Dict[str, Tuple[Vector, str, object]] = {}
        if has_end_constraint and has_trailing_body_keys:
            scene.frame_set(effective_end)
            context.view_layer.update()
            for bn in target_bones:
                if not _has_bone_key_at_or_after(action, bn, effective_end, ignore_generated=True):
                    if pb := pbones.get(bn):
                        end_anchor_poses[bn] = _capture_pbone_local_pose(pb)

        # 開始・終了端点の foot_ik アーマチュア空間 XY はクリーンな既存モーション状態からサンプルする
        start_foot_xy: Dict[str, Vector] = {}
        end_foot_xy: Dict[str, Vector] = {}
        if foot_lock and preserve_endpoints:
            scene.frame_set(effective_start)
            context.view_layer.update()
            for sfx in (".L", ".R"):
                if pb_f := pbones.get(f"foot_ik{sfx}"):
                    start_foot_xy[sfx] = pb_f.matrix.to_translation().copy()
        if foot_lock and preserve_endpoints and has_end_constraint:
            scene.frame_set(effective_end)
            context.view_layer.update()
            for sfx in (".L", ".R"):
                if pb_f := pbones.get(f"foot_ik{sfx}"):
                    end_foot_xy[sfx] = pb_f.matrix.to_translation().copy()

        user_inner_frames: Set[Tuple[str, int]] = set()
        if action is not None:
            body_set = set(BODY_CONTROL_BONES)
            for fc in action.fcurves:
                dp = fc.data_path
                if not dp.startswith('pose.bones["'):
                    continue
                bname = dp.split('"')[1]
                if bname not in body_set:
                    continue
                to_remove = []
                for kp in fc.keyframe_points:
                    if f_write_start - 0.1 <= kp.co.x <= f_write_end + 0.1:
                        if kp.type != "GENERATED" and (start_frame + 0.1) < kp.co.x < (end_frame - 0.1):
                            user_inner_frames.add((bname, int(round(kp.co.x))))
                        to_remove.append(kp)
                for kp in reversed(to_remove):
                    fc.keyframe_points.remove(kp, fast=True)
                if to_remove:
                    fc.update()

        write_set: Set[int] = set(range(f_write_start, f_write_end + 1, step))
        if f_write_end >= f_write_start:
            write_set.add(f_write_end)
        if use_merge_in:
            # 前側クロスフェード・マージ区間は滑らかな移行のため 1F 密ベイク
            mi_lo = max(f_write_start, effective_start)
            mi_hi = min(f_write_end, merge_in_end)
            if mi_hi >= mi_lo:
                write_set.update(range(mi_lo, mi_hi + 1))
        if use_merge:
            # 後側クロスフェード・マージ区間は滑らかな収束のため 1F 密ベイク
            m_lo = max(f_write_start, merge_start)
            m_hi = min(f_write_end, effective_end)
            if m_hi >= m_lo:
                write_set.update(range(m_lo, m_hi + 1))
        if boundary_smooth > 0 and f_write_end >= f_write_start:
            # 境界内側および前後マージ入口・出口のスムージング品質確保のため境界周辺を 1F 密ベイク
            bs_w = max(1, int(boundary_smooth))
            if keep_start_body or start_anchor_poses:
                b_start_edge = merge_in_end if use_merge_in else effective_start
                write_set.update(
                    fr for fr in range(max(f_write_start, b_start_edge - bs_w), min(f_write_end, b_start_edge + bs_w) + 1)
                )
                if use_merge_in:
                    write_set.update(
                        fr for fr in range(f_write_start, min(f_write_end, effective_start + bs_w) + 1)
                    )
            if has_end_constraint and (keep_end_body or end_anchor_poses):
                b_edge = merge_start if use_merge else effective_end
                write_set.update(
                    fr for fr in range(max(f_write_start, b_edge - bs_w), min(f_write_end, b_edge + bs_w) + 1)
                )
        if step > 1 and f_write_end >= f_write_start:
            # root ボーンが後から追いかけてくる移動・回転区間では 1F 密ベイクにして非キーフレームのベジェ補間滑りを排除
            write_set.update(_detect_moving_root_frames(context, rig, f_write_start, f_write_end))
        write_frames = sorted(write_set)

        write_kfs = [
            max(0.0, min(float(num_kf - 1), (fr - effective_start) * (kimodo_fps / scene_fps)))
            for fr in write_frames
        ]

        # 汎用フットロック前処理:
        # 1) 立位停止中の位置合わせスライドを直前/直後の移動区間へ滑らかに吸収
        # 2) 各支持脚の接地ロック区間を検出
        if foot_lock:
            constraint_kfs = meta.get("constraint_kfs") or [0, num_kf - 1]
            hips_shift_yup = _compute_soma_stationary_root_shifts(
                ppos_all,
                hips_idx,
                l_toe_idx,
                r_toe_idx,
                l_foot_idx,
                r_foot_idx,
                kimodo_fps,
                constraint_kfs,  # type: ignore[arg-type]
                has_end_constraint=has_end_constraint,
                soma_toe_floor_y=soma_toe_floor_y,
                soma_foot_floor_y=soma_foot_floor_y,
            )
            ppos_for_lock = ppos_all + hips_shift_yup[:, None, :].astype(np.float32)
            foot_lock_segs: Dict[str, List[Tuple[int, int]]] = {
                ".L": _detect_foot_lock_segments(
                    ppos_for_lock, l_toe_idx, l_foot_idx, write_kfs, kimodo_fps,
                    soma_toe_floor_y=soma_toe_floor_y, soma_foot_floor_y=soma_foot_floor_y,
                ),
                ".R": _detect_foot_lock_segments(
                    ppos_for_lock, r_toe_idx, r_foot_idx, write_kfs, kimodo_fps,
                    soma_toe_floor_y=soma_toe_floor_y, soma_foot_floor_y=soma_foot_floor_y,
                ),
            }
        else:
            hips_shift_yup = np.zeros((num_kf, 3), dtype=np.float64)
            foot_lock_segs = {".L": [], ".R": []}

        # write_frames インデックス -> (seg_start, seg_end) の高速ルックアップ
        foot_seg_lookup: Dict[str, Dict[int, Tuple[int, int]]] = {".L": {}, ".R": {}}
        for sfx in (".L", ".R"):
            for seg in foot_lock_segs[sfx]:
                for wi_idx in range(seg[0], seg[1] + 1):
                    foot_seg_lookup[sfx][wi_idx] = seg

        seg_anchors: Dict[Tuple[str, int, int], Vector] = {}
        last_lock_offset: Dict[str, Tuple[int, Vector]] = {}

        def sample_delta(joint_name: str, kf_float: float) -> Matrix:
            ji = idx_by_name.get(joint_name)
            if ji is None:
                return Matrix.Identity(3)
            i0 = max(0, min(num_kf - 1, int(math.floor(kf_float))))
            i1 = max(0, min(num_kf - 1, i0 + 1))
            alpha = kf_float - i0
            r0 = M_KB @ (R_uncanon_yup @ Matrix(grot_all[i0, ji].tolist())) @ M_BK
            if i0 == i1 or alpha <= 1e-6:
                return r0
            r1 = M_KB @ (R_uncanon_yup @ Matrix(grot_all[i1, ji].tolist())) @ M_BK
            return _slerp_rotmat(r0, r1, alpha)

        def sample_joint_y(j_idx: int, kf_float: float) -> Optional[float]:
            if j_idx < 0:
                return None
            i0 = max(0, min(num_kf - 1, int(math.floor(kf_float))))
            i1 = max(0, min(num_kf - 1, i0 + 1))
            alpha = kf_float - i0
            y0 = float(ppos_all[i0, j_idx, 1])
            y1 = float(ppos_all[i1, j_idx, 1])
            return y0 * (1.0 - alpha) + y1 * alpha

        def sample_hips_pos(kf_float: float, d_hips_mat: Matrix) -> Vector:
            i0 = max(0, min(num_kf - 1, int(math.floor(kf_float))))
            i1 = max(0, min(num_kf - 1, i0 + 1))
            alpha = kf_float - i0
            v0 = Vector([float(ppos_all[i0, hips_idx, c] + hips_shift_yup[i0, c]) for c in range(3)])
            v1 = Vector([float(ppos_all[i1, hips_idx, c] + hips_shift_yup[i1, c]) for c in range(3)])
            p0 = M_KB @ (R_uncanon_yup @ v0)
            p1 = M_KB @ (R_uncanon_yup @ v1)
            p = p0.lerp(p1, alpha) * inv_scale
            return Vector((
                orig_arm.x + (p.x - k0_hips_arm.x),
                orig_arm.y + (p.y - k0_hips_arm.y),
                floor_z + p.z,
            )) + (d_hips_mat @ torso_rest_offset)

        n_write = len(write_frames)
        prev_pull_dz: Optional[float] = None
        prev_kf_float: float = write_kfs[0] if write_kfs else 0.0
        for wi, fr in enumerate(write_frames):
            scene.frame_set(fr)
            kf_float = write_kfs[wi]

            for pnm in saved_ik_fk:
                pbones[pnm]["IK_FK"] = 1.0
            rig.update_tag(refresh={"DATA"})
            context.view_layer.update()
            for nm in ("hips", "Pelvis_fk", "Spine_fk", "Spine1_fk", "Spine2_fk"):
                if pb := pbones.get(nm):
                    _zero_pbone_rotation(pb)
                    pb.location = Vector((0.0, 0.0, 0.0))

            d_hips = sample_delta("Hips", kf_float)
            d_chest = sample_delta("Chest", kf_float)
            _apply_armature_delta_to_pbone(context, torso_pb, d_hips, set_location_arm=sample_hips_pos(kf_float, d_hips))
            if hips_pb:
                _zero_pbone_rotation(hips_pb)
            _apply_chest_compensated(context, rig, chest_pb, d_chest)
            _apply_armature_delta_to_pbone(context, pbones.get("neck"), sample_delta("Neck1", kf_float))
            _apply_armature_delta_to_pbone(context, pbones.get("head"), sample_delta("Head", kf_float))

            for side, sp in (("L", "Left"), ("R", "Right")):
                sfx = f".{side}"
                if sh_pb := pbones.get(f"shoulder{sfx}"):
                    _apply_armature_delta_to_pbone(
                        context, sh_pb, _soft_clavicle_delta(d_chest, sample_delta(f"{sp}Shoulder", kf_float))
                    )
                d_shin = sample_delta(f"{sp}Shin", kf_float)
                for rb, sj in (
                    (f"upper_arm_fk{sfx}", f"{sp}Arm"), (f"forearm_fk{sfx}", f"{sp}ForeArm"),
                    (f"hand_fk{sfx}", f"{sp}Hand"), (f"thigh_fk{sfx}", f"{sp}Leg"),
                    (f"shin_fk{sfx}", f"{sp}Shin"), (f"foot_fk{sfx}", f"{sp}Foot"),
                ):
                    if pb := pbones.get(rb):
                        d_j = (
                            _soft_limit_foot_plantarflexion(
                                sample_delta(sj, kf_float), d_shin, foot_rest_dirs.get(sfx)
                            )
                            if rb == f"foot_fk{sfx}"
                            else sample_delta(sj, kf_float)
                        )
                        _apply_armature_delta_to_pbone(
                            context, pb, d_j @ align_cache.get(rb, Matrix.Identity(3))
                        )
                if to_pb := pbones.get(f"toe_fk{sfx}"):
                    _zero_pbone_rotation(to_pb)
                if to_ik_pb := pbones.get(f"toe_ik{sfx}"):
                    _zero_pbone_rotation(to_ik_pb)

            # ジャンプ以外の接地フレームでは SOMA のつま先・踵（足首）双方のクリアランスで連続的に床接地を整合
            context.view_layer.update()
            y_lt = sample_joint_y(l_toe_idx, kf_float)
            y_rt = sample_joint_y(r_toe_idx, kf_float)
            y_lf = sample_joint_y(l_foot_idx, kf_float)
            y_rf = sample_joint_y(r_foot_idx, kf_float)

            def _side_clearance(y_toe: Optional[float], y_foot: Optional[float]) -> Optional[float]:
                cs = []
                if y_toe is not None:
                    cs.append(y_toe - soma_toe_floor_y)
                if y_foot is not None:
                    cs.append(y_foot - soma_foot_floor_y)
                return min(cs) if cs else None

            c_lf_only = (y_lf - soma_foot_floor_y) if y_lf is not None else None
            c_rf_only = (y_rf - soma_foot_floor_y) if y_rf is not None else None
            c_l = _side_clearance(y_lt, y_lf)
            c_r = _side_clearance(y_rt, y_rf)
            soma_clears = [c for c in (c_l, c_r) if c is not None]
            ank_clears = [c for c in (c_lf_only, c_rf_only) if c is not None]
            rig_foot_zs = [z for z in (_get_side_foot_min_z(rig, ".L"), _get_side_foot_min_z(rig, ".R")) if z is not None]
            dt_kf = max(1.0, kf_float - prev_kf_float) if wi > 0 else 1.0
            prev_kf_float = kf_float
            max_delta_pull = 0.008 * root_scale_meta * dt_kf

            if soma_clears and rig_foot_zs and torso_pb is not None:
                cur_min_z = min(rig_foot_zs)
                raw_err = floor_z - cur_min_z
                if raw_err >= 0.0:
                    # ジャンプ空中・着地含む全フレームで床めり込みを即時・無条件防止
                    dz = raw_err
                    prev_pull_dz = min(0.0, (prev_pull_dz + max_delta_pull) if prev_pull_dz is not None else 0.0)
                else:
                    c_min = max(0.0, min(soma_clears))
                    ank_min = max(0.0, min(ank_clears)) if ank_clears else c_min
                    # 両足首とも浮き上がっている離陸蹴り出し／着地アプローチでは底屈による過剰引き下げを防ぐ
                    eff_clear = c_min + 0.65 * max(0.0, ank_min - 0.020)
                    c0, c1 = 0.012, 0.038
                    if eff_clear <= c0:
                        w_ground = 1.0
                    elif eff_clear >= c1:
                        w_ground = 0.0
                    else:
                        u = (eff_clear - c0) / (c1 - c0)
                        w_ground = 1.0 - u * u * (3.0 - 2.0 * u)

                    want_pull = w_ground * max(-0.045 * root_scale_meta, raw_err)
                    if prev_pull_dz is None:
                        cur_pull = want_pull if w_ground >= 0.99 else 0.0
                    else:
                        diff_pull = want_pull - prev_pull_dz
                        if abs(diff_pull) > max_delta_pull:
                            cur_pull = prev_pull_dz + math.copysign(max_delta_pull, diff_pull)
                        else:
                            cur_pull = want_pull
                    # スルーレート復帰中も床面より下へは絶対にめり込ませない
                    cur_pull = max(raw_err, min(0.0, cur_pull))
                    prev_pull_dz = cur_pull
                    dz = cur_pull

                if abs(dz) > 1e-4:
                    _translate_pbone_arm(context, torso_pb, Vector((0.0, 0.0, dz)))
                    context.view_layer.update()

            _snap_limbs_fk_to_ik(context, rig)

            for pnm, val in saved_ik_fk.items():
                pbones[pnm]["IK_FK"] = val
            apply_arm_mode_to_rig(rig, arm_mode)
            _enable_ik_pole_vectors(
                rig,
                check_arms=(not _use_arm_fk),
                check_legs=True,
            )
            rig.update_tag(refresh={"DATA"})
            context.view_layer.update()

            # 接地支持脚の床滑り防止 (アーマチュア空間 XY ロック + 離陸時スムーズ減衰)
            if foot_lock:
                for sfx in (".L", ".R"):
                    ft_ik = pbones.get(f"foot_ik{sfx}")
                    if ft_ik is None:
                        continue
                    seg = foot_seg_lookup[sfx].get(wi)
                    if seg is not None:
                        seg_key = (sfx, seg[0], seg[1])
                        if seg_key not in seg_anchors:
                            if seg[0] == 0 and preserve_endpoints and sfx in start_foot_xy:
                                seg_anchors[seg_key] = start_foot_xy[sfx].copy()
                            elif seg[1] == (n_write - 1) and preserve_endpoints and has_end_constraint and sfx in end_foot_xy:
                                seg_anchors[seg_key] = end_foot_xy[sfx].copy()
                            else:
                                seg_anchors[seg_key] = ft_ik.matrix.to_translation().copy()
                        target_anc = seg_anchors[seg_key]
                        # 終端アンカーへ途中から入る初フレームのみ 50% ブレンドして急スナップを防ぐ
                        if wi == seg[0] and seg[0] > 0 and seg[1] > seg[0]:
                            cur_p = ft_ik.matrix.to_translation()
                            if math.hypot(target_anc.x - cur_p.x, target_anc.y - cur_p.y) > 0.01:
                                target_anc = cur_p.lerp(target_anc, 0.5)
                        c_ank_side = c_lf_only if sfx == ".L" else c_rf_only
                        allow_drop_side = c_ank_side is None or c_ank_side <= 0.022
                        applied_delta = _apply_foot_ik_xy_lock(
                            context, rig, sfx, target_anc, allow_torso_drop=allow_drop_side
                        )
                        if wi == seg[1]:
                            last_lock_offset[sfx] = (wi, applied_delta)
                    elif sfx in last_lock_offset:
                        prev_end_wi, prev_off = last_lock_offset[sfx]
                        gap_w = wi - prev_end_wi
                        if 1 <= gap_w <= 3 and prev_off.length >= 1e-4:
                            decay = (0.70, 0.40, 0.15)[gap_w - 1]
                            cur_pos = ft_ik.matrix.to_translation()
                            _apply_foot_ik_xy_lock(
                                context, rig, sfx, cur_pos + prev_off * decay, allow_torso_drop=False
                            )
                        else:
                            del last_lock_offset[sfx]

            # 前側オーバーラップ・クロスフェードマージ区間: 既存モーキャップ元ポーズから Kimodo 生成ポーズへ C2 Smootherstep でブレンド
            if use_merge_in and fr <= merge_in_end and fr in orig_merge_in_poses:
                t_in = max(0.0, min(1.0, (fr - effective_start) / max(1, merge_in_end - effective_start)))
                alpha_orig_in = 1.0 - _smootherstep(t_in)
                orig_fr_in = orig_merge_in_poses[fr]
                for bn, pose_data in orig_fr_in.items():
                    if pb := pbones.get(bn):
                        _blend_pbone_to_pose(pb, pose_data, alpha_orig_in)

            # 後側オーバーラップ・クロスフェードマージ区間: Kimodo 生成ポーズから既存モーキャップ元ポーズへ C2 Smootherstep でブレンド
            if use_merge and fr >= merge_start and fr in orig_merge_poses:
                t_m = max(0.0, min(1.0, (fr - merge_start) / max(1, effective_end - merge_start)))
                alpha_orig = _smootherstep(t_m)
                orig_fr = orig_merge_poses[fr]
                for bn, pose_data in orig_fr.items():
                    if pb := pbones.get(bn):
                        _blend_pbone_to_pose(pb, pose_data, alpha_orig)

            _keyframe_body_for_mode(rig, fr, arm_mode=arm_mode)
            act_cur = rig.animation_data.action if rig.animation_data else None
            if act_cur is not None:
                for aux_bn in ("MCH-forearm_ik.L", "MCH-forearm_ik.R", "MCH-shin_ik.L", "MCH-shin_ik.R"):
                    if _has_bone_rot_fcurve(act_cur, aux_bn):
                        _keyframe_pbone(pbones.get(aux_bn), fr, loc=False, rot=True)
                if arm_mode != "KEEP":
                    for sfx in (".L", ".R"):
                        _keyframe_switch_prop_if_animated(rig, f"upper_arm_parent{sfx}", "IK_FK", fr)
                if not _use_arm_fk:
                    for sfx in (".L", ".R"):
                        _keyframe_switch_prop_if_animated(rig, f"upper_arm_parent{sfx}", "pole_vector", fr)
                for sfx in (".L", ".R"):
                    _keyframe_switch_prop_if_animated(rig, f"thigh_parent{sfx}", "pole_vector", fr)
            frames_written += 1

        # 元 Action で終端/開始以降にキーを持たない未キーボーン (chest / hips 等) の端点アンカーを書き込み、
        # 補完区間のホールドが後続/先行アニメーション全体を汚染するのを防ぐ
        anchor_written: List[Tuple[int, str]] = []
        loc_anchor_bones = {
            "torso", "hand_ik.L", "hand_ik.R", "upper_arm_ik_target.L", "upper_arm_ik_target.R",
            "foot_ik.L", "foot_ik.R", "thigh_ik_target.L", "thigh_ik_target.R",
        }
        rot_skip_anchor = {
            "upper_arm_ik_target.L", "upper_arm_ik_target.R",
            "thigh_ik_target.L", "thigh_ik_target.R",
        }
        for anc_fr, anc_dict in ((effective_start, start_anchor_poses), (effective_end, end_anchor_poses)):
            if not anc_dict:
                continue
            scene.frame_set(anc_fr)
            context.view_layer.update()
            for bn, pose_data in anc_dict.items():
                if pb := pbones.get(bn):
                    _restore_pbone_local_pose(pb, pose_data)
                    _keyframe_pbone(pb, anc_fr, loc=(bn in loc_anchor_bones), rot=(bn not in rot_skip_anchor))
                    anchor_written.append((anc_fr, bn))

        # 書き込んだ AI 生成キーへ GENERATED タグを付与（再生成時に制約へ混入させない）
        act_after = rig.animation_data.action if rig.animation_data else None
        if act_after is not None:
            body_set = set(BODY_CONTROL_BONES)
            keep_set: Set[Tuple[str, int]] = user_inner_frames if preserve_user_inner_tags else set()
            tag_lo = (effective_start + 0.1) if keep_start_body else (effective_start - 0.1)
            tag_hi = (effective_end - 0.1) if keep_end_body else (effective_end + 0.1)
            anchor_set = {(fr, bn) for fr, bn in anchor_written}
            for fc in act_after.fcurves:
                dp = fc.data_path
                if not dp.startswith('pose.bones["'):
                    continue
                bname = dp.split('"')[1]
                if bname not in body_set:
                    continue
                for kp in fc.keyframe_points:
                    kf_int = int(round(kp.co.x))
                    if (tag_lo < kp.co.x <= tag_hi and (bname, kf_int) not in keep_set) or ((kf_int, bname) in anchor_set and abs(kp.co.x - kf_int) < 0.1):
                        kp.type = "GENERATED"

            # F-Curve がグループ未所属 (Object Transforms 扱い) にならないよう全対象ボーンをグループ化
            _assign_fcurves_to_bone_groups(act_after, target_bones)

        # 360° 回転や端点保護境界でのクォータニオン符号反転・オイラー飛びを一括解消
        _ensure_action_rot_continuity(rig, BODY_CONTROL_BONES, effective_start, effective_end)

        # 境界自動スムージング（端点の固定ユーザー/アンカーキーへ滑らかに接続）
        if boundary_smooth > 1:
            smooth_bounds: List[Tuple[int, str]] = []
            if (preserve_endpoints or use_merge_in) and (keep_start_body or start_anchor_poses):
                smooth_bounds.append((effective_start, "LEFT"))
            if has_end_constraint and (keep_end_body or end_anchor_poses):
                smooth_bounds.append((effective_end, "RIGHT"))
            if smooth_bounds:
                _smooth_boundary_transitions(
                    rig,
                    target_bones,
                    smooth_bounds,
                    smooth_width=int(boundary_smooth),
                    foot_lock=foot_lock,
                )

        return frames_written
    finally:
        for pnm, val in saved_ik_fk.items():
            if pb := pbones.get(pnm):
                pb["IK_FK"] = val
        apply_arm_mode_to_rig(rig, arm_mode)
        _enable_ik_pole_vectors(rig, check_arms=(not _use_arm_fk), check_legs=True)
        rig.update_tag(refresh={"DATA"})
        scene.frame_set(saved_frame)
        context.view_layer.update()
