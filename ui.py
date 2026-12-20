# -*- coding: utf-8 -*-
"""Nakawari Poser — 非ゴチャつき独立サブパネル・オペレータ・Preferences。"""

import os
import threading
from typing import Any, Dict, List, Optional, Tuple

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import AddonPreferences, Operator, Panel, PropertyGroup

from . import camera_bridge, rigify_bridge, setup_manager
from .client import get_client


def _root_package() -> str:
    return __package__ or "nakawari_poser"


def _get_prefs(context: Optional[bpy.types.Context] = None) -> Optional[AddonPreferences]:
    ctx = context or bpy.context
    try:
        addon = ctx.preferences.addons.get(_root_package())
        return addon.preferences if addon else None
    except Exception:
        return None


def _resolve_ai_root(context: Optional[bpy.types.Context] = None) -> str:
    prefs = _get_prefs(context)
    if prefs is not None:
        raw = (getattr(prefs, "ai_root", "") or "").strip()
        if raw:
            return os.path.abspath(bpy.path.abspath(os.path.expanduser(raw)))
    return setup_manager.default_ai_root()


def _resolve_sam_dir(context: Optional[bpy.types.Context] = None) -> str:
    root = _resolve_ai_root(context)
    prefs = _get_prefs(context)
    custom = (getattr(prefs, "sam_model_dir", "") or "").strip() if prefs is not None else ""
    if custom:
        custom = os.path.abspath(bpy.path.abspath(os.path.expanduser(custom)))
    return setup_manager.sam_model_dir(root, custom)


def _resolve_hf_token(context: Optional[bpy.types.Context] = None) -> str:
    prefs = _get_prefs(context)
    return (getattr(prefs, "hf_token", "") or "").strip() if prefs is not None else ""


def _is_rigify_armature(obj: Optional[bpy.types.Object]) -> bool:
    if obj is None or obj.type != "ARMATURE" or obj.data is None:
        return False
    if camera_bridge.resolve_dolly_rig_and_cam(obj)[0] is not None:
        return False
    bones = obj.data.bones
    if "torso" in bones and ("foot_ik.L" in bones or "hand_ik.L" in bones):
        return True
    return obj.name.startswith("RIG-")


def _resolve_target_rig(context: bpy.types.Context) -> Optional[bpy.types.Object]:
    ai = context.scene.nakawari_poser
    if ai.target_rig is not None and ai.target_rig.type == "ARMATURE":
        return ai.target_rig

    active = context.active_object
    if _is_rigify_armature(active):
        return active

    for obj in context.scene.objects:
        if _is_rigify_armature(obj):
            return obj
    return None


def _tag_view3d_redraw() -> None:
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


# ---------------------------------------------------------------------------
# Addon Preferences (環境パス・自動セットアップを邪魔にならない場所へ集約)
# ---------------------------------------------------------------------------

class NakawariPoserAddonPreferences(AddonPreferences):
    bl_idname = _root_package()

    ai_root: StringProperty(
        name="AI Environment Root",
        subtype="DIR_PATH",
        default=setup_manager.default_ai_root(),
        description="Directory for the dedicated venv, models, and repositories",
    )
    sam_model_dir: StringProperty(
        name="SAM 3D Body Model Dir",
        subtype="DIR_PATH",
        default="",
        description="Leave blank to use <AI Environment Root>/models/sam3d_body",
    )
    hf_token: StringProperty(
        name="Hugging Face Token (Optional)",
        subtype="PASSWORD",
        default="",
        description="Only needed for initial auto-download of SAM 3D Body (leave blank if already placed)",
    )

    def draw(self, context):
        layout = self.layout
        box = layout.box()
        box.label(text="AI Pose (SAM 3D Body) & Inbetween (Kimodo SOMA) Environment", icon="PREFERENCES")
        box.prop(self, "ai_root")
        box.prop(self, "sam_model_dir")
        box.prop(self, "hf_token")

        root = _resolve_ai_root(context)
        sdir = _resolve_sam_dir(context)
        v_ok = setup_manager.is_venv_ready(root)
        s_ok = setup_manager.is_sam_ready(root, sdir)
        k_ok = setup_manager.is_kimodo_ready(root)

        row = box.row(align=True)
        row.label(text=f"Venv: {'OK' if v_ok else 'Missing'}", icon="CHECKMARK" if v_ok else "ERROR")
        row.label(text=f"SAM3D: {'OK' if s_ok else 'Missing'}", icon="CHECKMARK" if s_ok else "INFO")
        row.label(text=f"Kimodo: {'OK' if k_ok else 'Missing'}", icon="CHECKMARK" if k_ok else "INFO")

        running, st, err, prog = setup_manager.get_install_state()
        if running:
            box.label(text=f"Installing ({int(prog * 100)}%): {st}", icon="TIME")
        else:
            if err:
                box.label(text=f"Error: {err}", icon="ERROR")
            act = box.row(align=True)
            act.operator("nakawari_poser.setup_env", icon="IMPORT")
            act.operator("nakawari_poser.reset_venv", icon="TRASH")

        credit_row = layout.row(align=True)
        credit_row.alignment = "CENTER"
        op = credit_row.operator(
            "wm.url_open",
            text="github.com/fnoji",
            icon="URL",
            emboss=False,
        )
        op.url = "https://github.com/fnoji"


# ---------------------------------------------------------------------------
# Scene Settings
# ---------------------------------------------------------------------------

_PROMPT_PRESETS = [
    ("NONE", "Select Preset...", ""),
    ("A person walks forward naturally.", "Walk forward", "Walk forward naturally"),
    ("A person turns around smoothly.", "Turn around", "Turn around smoothly"),
    ("A person waves their right hand happily.", "Wave right hand", "Wave right hand happily"),
    ("A person jumps in place and lands softly.", "Jump in place", "Jump in place and land softly"),
    ("A person sits down calmly.", "Sit down", "Sit down calmly"),
    ("A person dances energetically.", "Dance", "Dance energetically"),
]


def _on_preset_selected(self, context) -> None:
    if self.prompt_preset and self.prompt_preset != "NONE":
        self.prompt_text = self.prompt_preset
        self.prompt_preset = "NONE"


def _poll_armature(self, obj: bpy.types.Object) -> bool:
    return obj is not None and obj.type == "ARMATURE"


def _poll_source_camera(self, obj: bpy.types.Object) -> bool:
    return (
        obj is not None
        and obj.type == "CAMERA"
        and camera_bridge.resolve_dolly_rig_and_cam(obj)[0] is None
    )


def _poll_dolly_rig(self, obj: bpy.types.Object) -> bool:
    if obj is None:
        return False
    rig, cam = camera_bridge.resolve_dolly_rig_and_cam(obj)
    return rig is not None and cam is not None


def _on_dolly_rig_updated(self, context) -> None:
    """スポイト等で子カメラ (Dolly_Camera) を拾った場合も親の Dolly_Rig へ自動正規化する。"""
    obj = self.dolly_rig
    if obj is None:
        return
    rig, _cam = camera_bridge.resolve_dolly_rig_and_cam(obj)
    if rig is not None and rig != obj:
        self.dolly_rig = rig


class NakawariPoserSettings(PropertyGroup):
    mode: EnumProperty(
        name="Mode",
        items=[
            ("POSE", "Image Pose", "Estimate full-body, wrist, and finger pose from a single image via SAM 3D Body"),
            ("INBETWEEN", "Inbetween", "Non-destructively generate inbetween motion across the target frame range"),
        ],
        default="POSE",
    )
    target_rig: PointerProperty(
        name="Target Rig",
        type=bpy.types.Object,
        poll=_poll_armature,
        description="Leave blank to auto-detect a Rigify control rig in the scene",
    )

    # --- Image Pose (SAM 3D Body) ---
    image_path: StringProperty(
        name="Image",
        subtype="FILE_PATH",
        default="",
        description="Image file to extract a pose from",
    )
    include_hands: BoolProperty(
        name="Hands",
        default=True,
        description="Enable Hand Decoder to apply wrists and all 15 finger joints",
    )
    arm_mode: EnumProperty(
        name="Arms",
        items=[
            ("IK", "IK", "Control and keyframe arms with IK controllers (hand_ik)"),
            ("FK", "FK", "Control and keyframe arms with FK controllers (upper_arm_fk, etc.) and show Arm (FK)"),
        ],
        default="IK",
        description="Arm control mode after applying (both IK/FK are snapped so you can switch later)",
    )
    ground_mode: EnumProperty(
        name="Ground",
        items=[
            ("AUTO_BOTH", "Auto Both", "Auto balance alignment, both-feet grounding, and sole leveling (recommended)"),
            ("SINGLE", "Lowest", "Ground only the lowest foot to rest sole height"),
            ("OFF", "Off", "Disable floor grounding and keep estimated height"),
        ],
        default="AUTO_BOTH",
        description="Floor grounding mode when applying a pose (preserves rest shoe/boot sole thickness)",
    )
    use_camera_calib: BoolProperty(
        name="Cam Calib",
        default=True,
        description="Estimate FoV and camera pitch/roll via GeoCalib to align with gravity",
    )
    missing_feet_mode: EnumProperty(
        name="Clipped Feet",
        items=[
            ("NATURAL_STAND", "Natural Stand", "Form a natural standing lower body with both feet grounded when feet are out of frame"),
            ("KEEP_CURRENT", "Keep Current", "Keep current hip position and leg pose and apply upper body only"),
            ("USE_ESTIMATE", "Use Estimate", "Use raw AI leg estimation even when feet are out of frame"),
        ],
        default="NATURAL_STAND",
        description="How to handle bust-up or knee-up images where feet are not visible",
    )
    level_tilt: BoolProperty(
        name="Level Spine",
        default=False,
        description="Force spine (hips to chest) upright for extreme high/low camera angles",
    )
    pose_insert_key: BoolProperty(
        name="Auto Key",
        default=True,
        description="Automatically insert keyframes at the current frame after applying",
    )
    import_camera: BoolProperty(
        name="Import Camera",
        default=False,
        description="Create or update a standard Blender camera matching estimated FoV, position, and roll",
    )
    source_camera: PointerProperty(
        name="Source Camera",
        type=bpy.types.Object,
        poll=_poll_source_camera,
        description="Target standard camera for import / source camera for Dolly retarget (auto-uses AI_Pose_Camera or active camera)",
    )
    dolly_rig: PointerProperty(
        name="Target Dolly Rig",
        type=bpy.types.Object,
        poll=_poll_dolly_rig,
        update=_on_dolly_rig_updated,
        description="Existing Dolly Camera Rig to transfer camera transform and lens into (never auto-creates a new rig)",
    )
    person_index: IntProperty(
        name="Person",
        default=0,
        min=0,
        max=16,
    )
    last_num_persons: IntProperty(default=1, min=1)
    last_pose_info: StringProperty(default="")

    # --- Inbetween (Kimodo SOMA) ---
    range_start: IntProperty(name="Start", default=1, min=0)
    range_end: IntProperty(name="End", default=61, min=1)
    prompt_text: StringProperty(
        name="Prompt",
        default="A person moves naturally.",
        description="English motion prompt (supports timed segments, e.g. walk / 60: wave right hand)",
    )
    prompt_preset: EnumProperty(
        name="Preset",
        items=_PROMPT_PRESETS,
        default="NONE",
        update=_on_preset_selected,
    )
    preserve_endpoints: BoolProperty(
        name="Keep Ends",
        default=True,
        description="Preserve start/end keyframes and bake inner frames only",
    )
    foot_lock: BoolProperty(
        name="Foot Lock",
        default=True,
        description="Automatically suppress foot sliding during stationary holds and stance phases",
    )
    inbetween_arm_mode: EnumProperty(
        name="Arms",
        items=[
            ("KEEP", "Auto", "Preserve existing FK/IK arm mode on the rig"),
            ("IK", "IK", "Switch and bake arms as IK controls"),
            ("FK", "FK", "Switch and bake arms as FK controls"),
        ],
        default="KEEP",
        description="Arm FK/IK mode used when baking inbetween motion",
    )
    boundary_smooth: IntProperty(
        name="Smooth",
        default=6,
        min=0,
        max=24,
        description="Frames inside start/end boundaries to smoothly blend into existing keyframes (0 = off)",
    )
    merge_in: IntProperty(
        name="Merge In",
        default=0,
        min=0,
        max=60,
        description="Overlap frames before Start to crossfade-merge from existing animation into generated motion (0 = off)",
    )
    merge_overlap: IntProperty(
        name="Merge Out",
        default=0,
        min=0,
        max=60,
        description="Overlap frames past End to crossfade-merge generated motion into existing animation (0 = off)",
    )
    constraint_mode: EnumProperty(
        name="Constraints",
        items=[
            (
                "USER_KEYS",
                "User Keys",
                "Use start, manual middle keys, and end (if user-keyed); auto-continues if end has no user key",
            ),
            (
                "ENDPOINTS_ONLY",
                "Endpoints",
                "Use start and end (if user-keyed) only and overwrite inner frames",
            ),
            (
                "START_ONLY",
                "Start Only",
                "Constrain start frame only and ignore end keyframes to freely continue motion",
            ),
        ],
        default="USER_KEYS",
        description="Keyframe constraints passed to motion generation",
    )
    diffusion_steps: IntProperty(
        name="Steps",
        default=50,
        min=10,
        max=100,
        description="Diffusion steps (higher = cleaner, ~50 is a good balance)",
    )
    key_step: IntProperty(
        name="Step",
        default=2,
        min=1,
        max=4,
        description="Keyframe baking interval (e.g. 2 gives sparse keys every 2 frames)",
    )
    seed: IntProperty(
        name="Seed",
        default=-1,
        min=-1,
        max=2147483647,
        description="-1 for random seed every run",
    )
    undo_action_name: StringProperty(default="")

    # --- UI State ---
    show_env: BoolProperty(name="Environment & Setup", default=False)
    busy_message: StringProperty(default="")


# ---------------------------------------------------------------------------
# 環境セットアップ・ワーカー制御オペレータ
# ---------------------------------------------------------------------------

class NAKAWARI_POSER_OT_setup_env(Operator):
    bl_idname = "nakawari_poser.setup_env"
    bl_label = "Auto Setup AI Env"
    bl_description = "Create dedicated Python 3.12 venv and install SAM 3D Body / Kimodo SOMA dependencies in the background"

    def execute(self, context):
        if setup_manager.is_installing():
            self.report({"WARNING"}, "Setup is already in progress.")
            return {"CANCELLED"}

        get_client().stop()
        root = _resolve_ai_root(context)
        sdir = _resolve_sam_dir(context)
        tok = _resolve_hf_token(context)

        setup_manager.start_auto_setup(root, hf_token=tok, sam_custom_dir=sdir)

        def _poll_redraw():
            _tag_view3d_redraw()
            return 0.5 if setup_manager.is_installing() else None

        bpy.app.timers.register(_poll_redraw, first_interval=0.5)
        self.report({"INFO"}, f"Started AI environment setup ({root})")
        return {"FINISHED"}


class NAKAWARI_POSER_OT_reset_venv(Operator):
    bl_idname = "nakawari_poser.reset_venv"
    bl_label = "Reset Venv Only"
    bl_description = "Safely delete only the dedicated venv folder while preserving models/"

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        if setup_manager.is_installing():
            self.report({"WARNING"}, "Cannot reset while setup is running.")
            return {"CANCELLED"}
        get_client().stop()
        root = _resolve_ai_root(context)
        try:
            setup_manager.reset_venv_only(root)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, "Venv reset complete (models folder preserved).")
        return {"FINISHED"}


class NAKAWARI_POSER_OT_worker_toggle(Operator):
    bl_idname = "nakawari_poser.worker_toggle"
    bl_label = "Start / Stop Worker"
    bl_description = "Manually start or stop the background AI worker process"

    def execute(self, context):
        cli = get_client()
        if cli.is_running:
            cli.stop()
            self.report({"INFO"}, "AI worker stopped.")
            return {"FINISHED"}

        root = _resolve_ai_root(context)
        if not setup_manager.venv_python(root):
            self.report({"ERROR"}, "AI environment is not set up. Run 'Auto Setup AI Env' first.")
            return {"CANCELLED"}

        ok, msg = cli.start(root)
        if not ok:
            self.report({"ERROR"}, msg)
            return {"CANCELLED"}
        self.report({"INFO"}, f"AI worker started: {msg}")
        return {"FINISHED"}


class NAKAWARI_POSER_OT_unload_vram(Operator):
    bl_idname = "nakawari_poser.unload_vram"
    bl_label = "Free VRAM"
    bl_description = "Unload resident models in the worker to free GPU memory"

    def execute(self, context):
        cli = get_client()
        if not cli.is_running:
            self.report({"INFO"}, "Worker is not running.")
            return {"FINISHED"}
        if cli.is_busy:
            self.report({"WARNING"}, "Cannot free VRAM while inference is running.")
            return {"CANCELLED"}
        root = _resolve_ai_root(context)
        ok, res = cli.unload_vram(root)
        if not ok:
            self.report({"ERROR"}, str(res.get("message", "Failed to free VRAM")))
            return {"CANCELLED"}
        self.report({"INFO"}, "AI model VRAM freed.")
        return {"FINISHED"}


class NAKAWARI_POSER_OT_cancel(Operator):
    bl_idname = "nakawari_poser.cancel"
    bl_label = "Cancel"
    bl_description = "Cancel the running AI inference request"

    def execute(self, context):
        get_client().request_cancel()
        context.scene.nakawari_poser.busy_message = ""
        self.report({"INFO"}, "Cancellation requested.")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# 1. Image Pose Estimation Operator (SAM 3D Body)
# ---------------------------------------------------------------------------

class NAKAWARI_POSER_OT_apply_pose_from_image(Operator):
    bl_idname = "nakawari_poser.apply_pose_from_image"
    bl_label = "Apply Pose from Image"
    bl_description = "Estimate full-body, wrist, and finger pose via SAM 3D Body and apply it to the Rigify rig"
    bl_options = {"REGISTER", "UNDO"}

    source: EnumProperty(
        items=[("clipboard", "Clipboard", ""), ("file", "File", "")],
        default="clipboard",
        options={"SKIP_SAVE"},
    )

    _timer = None
    _done: bool = False
    _result: Optional[Tuple[bool, Dict[str, Any]]] = None
    _rig_name: str = ""
    _progress_msg: str = ""

    def invoke(self, context, event):
        cli = get_client()
        if cli.is_busy:
            self.report({"WARNING"}, "Another AI task is already running.")
            return {"CANCELLED"}

        rig = _resolve_target_rig(context)
        if rig is None:
            self.report({"ERROR"}, "No target Rigify rig found.")
            return {"CANCELLED"}

        root = _resolve_ai_root(context)
        sdir = _resolve_sam_dir(context)
        if not setup_manager.venv_python(root):
            self.report({"ERROR"}, "AI environment is not set up. Use 'Environment & Setup' below.")
            return {"CANCELLED"}
        if not setup_manager.is_sam_ready(root, sdir):
            self.report({"ERROR"}, f"SAM 3D Body models (model.ckpt / mhr_model.pt) not found: {sdir}")
            return {"CANCELLED"}

        ai = context.scene.nakawari_poser
        img_path = ""
        if self.source == "file":
            img_path = bpy.path.abspath(ai.image_path).strip()
            if not img_path or not os.path.isfile(img_path):
                self.report({"ERROR"}, "Please select a valid image file.")
                return {"CANCELLED"}

        self._rig_name = rig.name
        self._done = False
        self._result = None
        self._progress_msg = "Preparing SAM 3D Body..."
        ai.busy_message = self._progress_msg

        include_hands = bool(ai.include_hands)
        person_idx = int(ai.person_index)
        use_camera_calib = bool(ai.use_camera_calib)
        src_mode = self.source

        def _on_prog(m: str) -> None:
            self._progress_msg = m

        def _worker() -> None:
            self._result = cli.estimate_pose(
                root,
                source=src_mode,
                image_path=img_path,
                sam_model_dir=sdir,
                include_hands=include_hands,
                person_index=person_idx,
                use_camera_calib=use_camera_calib,
                use_person_detector=True,
                progress_cb=_on_prog,
            )
            self._done = True

        threading.Thread(target=_worker, daemon=True).start()
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.15, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        ai = context.scene.nakawari_poser
        if not self._done:
            if ai.busy_message != self._progress_msg:
                ai.busy_message = self._progress_msg
                _tag_view3d_redraw()
            return {"PASS_THROUGH"}

        context.window_manager.event_timer_remove(self._timer)
        self._timer = None
        ai.busy_message = ""

        ok, res = self._result or (False, {"message": "Empty result"})
        if not ok:
            self.report({"ERROR"}, str(res.get("message", "Pose estimation failed")))
            _tag_view3d_redraw()
            return {"CANCELLED"}

        rig = bpy.data.objects.get(self._rig_name)
        if rig is None:
            self.report({"ERROR"}, f"Target rig not found: {self._rig_name}")
            return {"CANCELLED"}

        ai.last_num_persons = max(1, int(res.get("num_persons", 1)))
        ai.person_index = int(res.get("person_index", 0))

        cam_ctx: Dict[str, Any] = {}
        try:
            keys = rigify_bridge.apply_mhr_pose_to_rig(
                context,
                rig,
                res,
                include_hands=bool(ai.include_hands),
                arm_mode=str(ai.arm_mode),
                ground_mode=str(ai.ground_mode),
                use_camera_calib=bool(ai.use_camera_calib),
                missing_feet_mode=str(ai.missing_feet_mode),
                level_tilt=bool(ai.level_tilt),
                insert_keyframes=bool(ai.pose_insert_key),
                camera_context_out=cam_ctx if ai.import_camera else None,
            )
        except Exception as exc:
            self.report({"ERROR"}, f"Rig apply error: {exc}")
            _tag_view3d_redraw()
            return {"CANCELLED"}

        imported_cam = None
        if ai.import_camera and cam_ctx:
            try:
                imported_cam = camera_bridge.create_or_update_camera_from_mhr(
                    context,
                    rig,
                    res,
                    cam_ctx,
                    target_camera=ai.source_camera,
                    set_active=True,
                    insert_keyframes=bool(ai.pose_insert_key),
                )
                if imported_cam is not None:
                    ai.source_camera = imported_cam
            except Exception as exc:
                self.report({"WARNING"}, f"Pose applied, but camera creation failed: {exc}")

        cam = res.get("camera") or {}
        fvis = res.get("feet_visibility") or {}
        info_parts: List[str] = []
        if cam.get("calibrated"):
            info_parts.append(
                f"FoV {cam.get('vfov_deg', 0.0):.0f}° P{cam.get('pitch_deg', 0.0):+.1f}° R{cam.get('roll_deg', 0.0):+.1f}°"
            )
        if imported_cam is not None:
            info_parts.append(f"Cam {imported_cam.data.lens:.1f}mm")
        if not fvis.get("any_foot", True):
            mode_lbl = {"NATURAL_STAND": "Natural Stand", "KEEP_CURRENT": "Keep Lower", "USE_ESTIMATE": "Raw Est"}.get(
                str(ai.missing_feet_mode), ""
            )
            info_parts.append(f"Clipped Feet -> {mode_lbl}")
        elif not fvis.get("both_feet", True):
            info_parts.append("1 Foot Visible")
        else:
            info_parts.append("Both Feet Visible")
        ai.last_pose_info = " / ".join(info_parts)

        lbl = res.get("label", "")
        hand_str = "+Hands" if ai.include_hands else ""
        cam_note = f" / {ai.last_pose_info}" if ai.last_pose_info else ""
        self.report({"INFO"}, f"Pose applied ({lbl}{hand_str} / Arms:{ai.arm_mode}{cam_note} / {keys} bones)")
        _tag_view3d_redraw()
        return {"FINISHED"}


class NAKAWARI_POSER_OT_retarget_to_dolly(Operator):
    bl_idname = "nakawari_poser.retarget_to_dolly"
    bl_label = "Transfer to Selected Dolly Rig"
    bl_description = "Transfer source camera position, rotation (including roll), and lens to the selected Dolly Camera Rig (never creates a new rig)"
    bl_options = {"REGISTER", "UNDO"}

    @staticmethod
    def _resolve_source_camera(context: bpy.types.Context) -> Optional[bpy.types.Object]:
        ai = context.scene.nakawari_poser
        if ai.source_camera is not None and ai.source_camera.type == "CAMERA":
            if camera_bridge.resolve_dolly_rig_and_cam(ai.source_camera)[0] is None:
                return ai.source_camera
        active = context.active_object
        if active is not None and active.type == "CAMERA":
            if camera_bridge.resolve_dolly_rig_and_cam(active)[0] is None:
                return active
        default_cam = bpy.data.objects.get("AI_Pose_Camera")
        if default_cam is not None and default_cam.type == "CAMERA":
            return default_cam
        sc_cam = context.scene.camera
        if sc_cam is not None and sc_cam.type == "CAMERA":
            if camera_bridge.resolve_dolly_rig_and_cam(sc_cam)[0] is None:
                return sc_cam
        return None

    @staticmethod
    def _resolve_target_dolly_rig(context: bpy.types.Context) -> Optional[bpy.types.Object]:
        ai = context.scene.nakawari_poser
        if ai.dolly_rig is not None:
            rig, cam = camera_bridge.resolve_dolly_rig_and_cam(ai.dolly_rig)
            if rig is not None and cam is not None:
                return rig
        active = context.active_object
        if active is not None:
            rig, cam = camera_bridge.resolve_dolly_rig_and_cam(active)
            if rig is not None and cam is not None:
                return rig
        return None

    def execute(self, context):
        ai = context.scene.nakawari_poser
        src_cam = self._resolve_source_camera(context)
        if src_cam is None:
            self.report({"ERROR"}, "Source standard camera not found. Enable 'Import Camera' or select a source camera first.")
            return {"CANCELLED"}

        target_dolly = self._resolve_target_dolly_rig(context)
        if target_dolly is None:
            self.report(
                {"ERROR"},
                "No target Dolly Rig selected. Please pick an existing Dolly Camera Rig in 'Target Dolly Rig'.",
            )
            return {"CANCELLED"}

        char_rig = _resolve_target_rig(context)
        try:
            dolly_rig, dolly_cam, n_frames = camera_bridge.retarget_camera_to_dolly_rig(
                context,
                src_cam,
                dolly_rig_obj=target_dolly,
                target_char_rig=char_rig,
                allow_create=False,
                bake_keyframes=True,
                insert_keyframes=bool(ai.pose_insert_key),
                set_active=True,
            )
        except Exception as exc:
            self.report({"ERROR"}, f"Dolly Rig transfer error: {exc}")
            return {"CANCELLED"}

        ai.source_camera = src_cam
        ai.dolly_rig = dolly_rig
        fr_note = f"{n_frames} frames baked" if n_frames > 1 else "current frame"
        self.report(
            {"INFO"},
            f"Transferred to Dolly Rig: {src_cam.name} -> {dolly_rig.name} ({dolly_cam.data.lens:.1f}mm / {fr_note})",
        )
        _tag_view3d_redraw()
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# 2. Inbetween Operator (Kimodo SOMA)
# ---------------------------------------------------------------------------

class NAKAWARI_POSER_OT_pick_selected_range(Operator):
    bl_idname = "nakawari_poser.pick_selected_range"
    bl_label = "Pick Range from Selected Keys"
    bl_description = "Set Start/End frames from selected keyframes in Dope Sheet / Action Editor"

    def execute(self, context):
        rig = _resolve_target_rig(context)
        if rig is None:
            self.report({"ERROR"}, "No target Rigify rig found.")
            return {"CANCELLED"}

        found = rigify_bridge.detect_selected_key_range(rig)
        ai = context.scene.nakawari_poser
        if found is None:
            ai.range_start = context.scene.frame_start
            ai.range_end = context.scene.frame_end
            self.report({"WARNING"}, "Fewer than 2 selected keyframes found; using scene frame range.")
            return {"FINISHED"}

        f0, f1, inner = found
        ai.range_start = f0
        ai.range_end = f1
        self.report({"INFO"}, f"Picked range: {f0}F - {f1}F ({len(inner)} keys)")
        return {"FINISHED"}


class NAKAWARI_POSER_OT_generate_inbetween(Operator):
    bl_idname = "nakawari_poser.generate_inbetween"
    bl_label = "Generate Inbetween"
    bl_description = "Generate inbetween motion across the range (or continue motion if end has no user key) and bake non-destructively"
    bl_options = {"REGISTER", "UNDO"}

    _timer = None
    _done: bool = False
    _result: Optional[Tuple[bool, Dict[str, Any]]] = None
    _rig_name: str = ""
    _start_f: int = 1
    _end_f: int = 61
    _meta: Dict[str, Any] = {}
    _progress_msg: str = ""

    def invoke(self, context, event):
        cli = get_client()
        if cli.is_busy:
            self.report({"WARNING"}, "Another AI task is already running.")
            return {"CANCELLED"}

        rig = _resolve_target_rig(context)
        if rig is None:
            self.report({"ERROR"}, "No target Rigify rig found.")
            return {"CANCELLED"}

        root = _resolve_ai_root(context)
        if not setup_manager.is_kimodo_ready(root):
            self.report({"ERROR"}, "Kimodo environment is not set up. Use 'Environment & Setup' below.")
            return {"CANCELLED"}

        ai = context.scene.nakawari_poser
        f0 = int(ai.range_start)
        f1 = int(ai.range_end)
        if f1 <= f0 + 1:
            self.report({"ERROR"}, "End frame must be at least 2 frames after Start frame.")
            return {"CANCELLED"}

        scene = context.scene
        scene_fps = float(scene.render.fps) / max(1e-6, float(scene.render.fps_base))
        try:
            constraints_data, meta = rigify_bridge.extract_soma_constraints_from_rig(
                context,
                rig,
                f0,
                f1,
                kimodo_fps=30.0,
                constraint_mode=str(ai.constraint_mode),
                merge_overlap=int(ai.merge_overlap),
                merge_in=int(ai.merge_in),
            )
        except Exception as exc:
            self.report({"ERROR"}, f"Failed to extract keyframe constraints: {exc}")
            return {"CANCELLED"}

        effective_start = int(meta["gen_start_frame"]) if meta.get("gen_start_frame") is not None else f0
        effective_end = int(meta.get("gen_end_frame", f1) or f1)
        prompts, num_frames_list = rigify_bridge.parse_prompt_segments(
            ai.prompt_text, effective_start, effective_end, scene_fps, kimodo_fps=30.0
        )
        total_kf = sum(num_frames_list)
        if total_kf > 300:
            self.report({"ERROR"}, f"Range is {total_kf}F @30fps, exceeding the 300F (10s) limit. Please shorten the range.")
            return {"CANCELLED"}

        self._rig_name = rig.name
        self._start_f = f0
        self._end_f = f1
        self._meta = meta
        self._done = False
        self._result = None
        self._progress_msg = "Preparing inference..."
        ai.busy_message = self._progress_msg

        seed = int(ai.seed)
        steps = int(ai.diffusion_steps)

        def _on_prog(m: str) -> None:
            self._progress_msg = m

        def _worker() -> None:
            self._result = cli.inbetween(
                root,
                prompts=prompts,
                num_frames_list=num_frames_list,
                constraints=constraints_data,
                seed=seed,
                diffusion_steps=steps,
                progress_cb=_on_prog,
            )
            self._done = True

        threading.Thread(target=_worker, daemon=True).start()
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.2, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        ai = context.scene.nakawari_poser
        if not self._done:
            if ai.busy_message != self._progress_msg:
                ai.busy_message = self._progress_msg
                _tag_view3d_redraw()
            return {"PASS_THROUGH"}

        context.window_manager.event_timer_remove(self._timer)
        self._timer = None
        ai.busy_message = ""

        ok, res = self._result or (False, {"message": "Empty result"})
        if not ok:
            self.report({"ERROR"}, str(res.get("message", "Inbetween generation failed")))
            _tag_view3d_redraw()
            return {"CANCELLED"}

        npz_path = str(res.get("path", ""))
        rig = bpy.data.objects.get(self._rig_name)
        if rig is None or not os.path.isfile(npz_path):
            self.report({"ERROR"}, "Generated result or target rig not found.")
            return {"CANCELLED"}

        try:
            bak_name = rigify_bridge.backup_rig_action_for_undo(rig)
            if bak_name:
                ai.undo_action_name = bak_name

            written = rigify_bridge.apply_kimodo_npz_to_rig(
                context,
                rig,
                npz_path,
                self._start_f,
                self._end_f,
                self._meta,
                arm_mode=str(ai.inbetween_arm_mode),
                preserve_endpoints=bool(ai.preserve_endpoints),
                preserve_user_inner_tags=(str(ai.constraint_mode) == "USER_KEYS"),
                foot_lock=bool(ai.foot_lock),
                key_step=int(ai.key_step),
                boundary_smooth=int(ai.boundary_smooth),
            )
        except Exception as exc:
            self.report({"ERROR"}, f"Inbetween bake error: {exc}")
            _tag_view3d_redraw()
            return {"CANCELLED"}
        finally:
            try:
                if os.path.isfile(npz_path):
                    os.unlink(npz_path)
            except OSError:
                pass

        gen_start = (
            int(self._meta["gen_start_frame"])
            if self._meta.get("gen_start_frame") is not None
            else self._start_f
        )
        merge_end = int(self._meta.get("merge_end_frame", 0) or 0)
        has_mi_done = gen_start < self._start_f
        has_mo_done = merge_end > self._end_f
        if has_mi_done or has_mo_done:
            m_parts: List[str] = []
            if has_mi_done:
                m_parts.append(f"{gen_start}F->")
            m_parts.append(f"{self._start_f}F-{self._end_f}F")
            if has_mo_done:
                m_parts.append(f"->{merge_end}F")
            self.report(
                {"INFO"},
                f"Inbetween done: {''.join(m_parts)} (Merged, {written} keys / fingers protected)",
            )
        else:
            self.report({"INFO"}, f"Inbetween done: {self._start_f}F-{self._end_f}F ({written} keys / fingers protected)")
        _tag_view3d_redraw()
        return {"FINISHED"}


class NAKAWARI_POSER_OT_undo_inbetween(Operator):
    bl_idname = "nakawari_poser.undo_inbetween"
    bl_label = "Undo"
    bl_description = "Restore the Action to its state before the last inbetween generation"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        rig = _resolve_target_rig(context)
        ai = context.scene.nakawari_poser
        if rig is None or not ai.undo_action_name:
            self.report({"WARNING"}, "No backup available to restore.")
            return {"CANCELLED"}
        if not rigify_bridge.restore_rig_action_from_undo(rig, ai.undo_action_name):
            self.report({"ERROR"}, "Failed to restore backup Action.")
            return {"CANCELLED"}
        self.report({"INFO"}, "Restored Action to pre-inbetween state.")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Main Panel (N-Panel: Nakawari Poser Tab)
# ---------------------------------------------------------------------------

class NAKAWARI_POSER_PT_main_panel(Panel):
    bl_label = "Nakawari Poser"
    bl_idname = "NAKAWARI_POSER_PT_main_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Nakawari Poser"

    def draw(self, context):
        layout = self.layout
        ai = context.scene.nakawari_poser
        cli = get_client()
        root = _resolve_ai_root(context)
        sdir = _resolve_sam_dir(context)

        # Mode switch tabs
        mode_row = layout.row(align=True)
        mode_row.prop(ai, "mode", expand=True)

        # Target rig selector
        rig = _resolve_target_rig(context)
        rig_row = layout.row(align=True)
        rig_row.prop(ai, "target_rig", text="Rig")
        if ai.target_rig is None:
            if rig is not None:
                rig_row.label(text=rig.name, icon="CHECKMARK")
            else:
                rig_row.label(text="No Rigify", icon="ERROR")

        # Busy indicator
        if ai.busy_message or cli.is_busy:
            busy_box = layout.box()
            row = busy_box.row(align=True)
            row.label(text=ai.busy_message or cli.status, icon="TIME")
            row.operator(NAKAWARI_POSER_OT_cancel.bl_idname, text="Cancel", icon="CANCEL")

        # --- Tab 1: Image Pose (SAM 3D Body) ---
        if ai.mode == "POSE":
            box = layout.box()
            clip_op = box.operator(
                NAKAWARI_POSER_OT_apply_pose_from_image.bl_idname,
                text="Apply from Clipboard",
                icon="PASTEDOWN",
            )
            clip_op.source = "clipboard"

            file_row = box.row(align=True)
            file_row.prop(ai, "image_path", text="")
            file_op = file_row.operator(
                NAKAWARI_POSER_OT_apply_pose_from_image.bl_idname,
                text="Apply",
                icon="IMAGE_DATA",
            )
            file_op.source = "file"

            arm_split = box.split(factor=0.28, align=True)
            arm_split.label(text="Arms")
            arm_btns = arm_split.row(align=True)
            arm_btns.prop(ai, "arm_mode", expand=True)

            gnd_split = box.split(factor=0.28, align=True)
            gnd_split.label(text="Ground")
            gnd_btns = gnd_split.row(align=True)
            gnd_btns.prop(ai, "ground_mode", expand=True)

            miss_split = box.split(factor=0.28, align=True)
            miss_split.label(text="Clipped")
            miss_btns = miss_split.row(align=True)
            miss_btns.prop(ai, "missing_feet_mode", expand=True)

            opt1 = box.row(align=True)
            opt1.prop(ai, "use_camera_calib", toggle=True)
            opt1.prop(ai, "include_hands", toggle=True)
            opt1.prop(ai, "level_tilt", toggle=True)
            opt1.prop(ai, "pose_insert_key", toggle=True)

            cam_row = box.row(align=True)
            cam_row.prop(ai, "import_camera", toggle=True, icon="CAMERA_DATA")

            show_cam_tools = (
                ai.import_camera
                or (ai.source_camera is not None)
                or (bpy.data.objects.get("AI_Pose_Camera") is not None)
            )
            if show_cam_tools:
                cbox = box.box()
                cbox.prop(ai, "source_camera", text="Source Cam")
                cbox.prop(ai, "dolly_rig", text="Dolly Rig")
                cbox.operator(NAKAWARI_POSER_OT_retarget_to_dolly.bl_idname, icon="OUTLINER_OB_CAMERA")

            if ai.last_pose_info:
                box.label(text=ai.last_pose_info, icon="CAMERA_DATA")

            if ai.last_num_persons > 1:
                box.prop(ai, "person_index", text=f"Person (of {ai.last_num_persons})")

        # --- Tab 2: Inbetween (Kimodo SOMA) ---
        else:
            box = layout.box()
            rng = box.row(align=True)
            rng.prop(ai, "range_start")
            rng.prop(ai, "range_end")
            rng.operator(NAKAWARI_POSER_OT_pick_selected_range.bl_idname, text="", icon="KEYFRAME_HLT")

            scene = context.scene
            fps = float(scene.render.fps) / max(1e-6, float(scene.render.fps_base))
            eff_start = max(0, ai.range_start - max(0, int(ai.merge_in)))
            eff_end = ai.range_end + max(0, int(ai.merge_overlap))
            has_mi = eff_start < ai.range_start
            has_mo = eff_end > ai.range_end
            kf = max(0, int(round((eff_end - eff_start) * 30.0 / fps)) + 1)
            sec = max(0.0, (eff_end - eff_start) / fps)
            info_row = box.row()
            if kf > 300:
                info_row.alert = True
                info_row.label(text=f"Over Limit: {kf}F @30fps (Max 300F)", icon="ERROR")
            elif has_mi or has_mo:
                parts: List[str] = []
                if has_mi:
                    parts.append(f"Merge {eff_start}-{ai.range_start}F")
                parts.append(f"Gen {ai.range_start}-{ai.range_end}F")
                if has_mo:
                    parts.append(f"Merge {ai.range_end}-{eff_end}F")
                info_row.label(text=f"{' -> '.join(parts)} ({kf}F)", icon="TIME")
            else:
                info_row.label(text=f"Range: {sec:.2f}s ({kf}F @30fps / Fingers Safe)", icon="TIME")

            box.prop(ai, "prompt_text", text="")
            box.prop(ai, "prompt_preset", text="")

            arm_split = box.split(factor=0.28, align=True)
            arm_split.label(text="Arms")
            arm_btns = arm_split.row(align=True)
            arm_btns.prop(ai, "inbetween_arm_mode", expand=True)

            con_split = box.split(factor=0.28, align=True)
            con_split.label(text="Keys")
            con_btns = con_split.row(align=True)
            con_btns.prop(ai, "constraint_mode", expand=True)

            opt = box.row(align=True)
            opt.prop(ai, "preserve_endpoints", toggle=True)
            opt.prop(ai, "foot_lock", toggle=True)

            opt2 = box.row(align=True)
            opt2.prop(ai, "diffusion_steps")
            opt2.prop(ai, "key_step")
            opt2.prop(ai, "boundary_smooth")

            opt3 = box.row(align=True)
            opt3.prop(ai, "merge_in")
            opt3.prop(ai, "merge_overlap")

            act = box.row(align=True)
            act.scale_y = 1.2
            act.operator(NAKAWARI_POSER_OT_generate_inbetween.bl_idname, icon="PLAY")
            undo_col = act.column(align=True)
            undo_col.enabled = bool(ai.undo_action_name and bpy.data.actions.get(ai.undo_action_name))
            undo_col.operator(NAKAWARI_POSER_OT_undo_inbetween.bl_idname, text="", icon="LOOP_BACK")

        # --- Collapsible Footer: Environment & Setup ---
        env_box = layout.box()
        hdr = env_box.row(align=True)
        hdr.prop(
            ai,
            "show_env",
            icon="TRIA_DOWN" if ai.show_env else "TRIA_RIGHT",
            emboss=False,
            text=f"Environment & Setup ({cli.status})",
        )
        if ai.show_env:
            v_ok = setup_manager.is_venv_ready(root)
            s_ok = setup_manager.is_sam_ready(root, sdir)
            k_ok = setup_manager.is_kimodo_ready(root)

            st_row = env_box.row(align=True)
            st_row.label(text=f"Venv:{'OK' if v_ok else 'No'}", icon="CHECKMARK" if v_ok else "ERROR")
            st_row.label(text=f"SAM3D:{'OK' if s_ok else 'No'}", icon="CHECKMARK" if s_ok else "INFO")
            st_row.label(text=f"Kimodo:{'OK' if k_ok else 'No'}", icon="CHECKMARK" if k_ok else "INFO")

            w_row = env_box.row(align=True)
            w_row.operator(
                NAKAWARI_POSER_OT_worker_toggle.bl_idname,
                text="Stop Worker" if cli.is_running else "Start Worker",
                icon="CANCEL" if cli.is_running else "PLAY",
            )
            w_row.operator(NAKAWARI_POSER_OT_unload_vram.bl_idname, icon="TRASH")

            running, st_msg, err_msg, prog = setup_manager.get_install_state()
            if running:
                env_box.label(text=f"Installing ({int(prog * 100)}%): {st_msg}", icon="TIME")
            else:
                if err_msg:
                    env_box.label(text=f"Failed: {err_msg}", icon="ERROR")
                s_row = env_box.row(align=True)
                s_row.operator(NAKAWARI_POSER_OT_setup_env.bl_idname, text="Auto Setup", icon="IMPORT")
                s_row.operator(NAKAWARI_POSER_OT_reset_venv.bl_idname, text="Reset Venv", icon="TRASH")

        # --- Persistent Footer Credit ---
        credit_row = layout.row(align=True)
        credit_row.alignment = "CENTER"
        op = credit_row.operator(
            "wm.url_open",
            text="github.com/fnoji",
            icon="URL",
            emboss=False,
        )
        op.url = "https://github.com/fnoji"


CLASSES = (
    NakawariPoserAddonPreferences,
    NakawariPoserSettings,
    NAKAWARI_POSER_OT_setup_env,
    NAKAWARI_POSER_OT_reset_venv,
    NAKAWARI_POSER_OT_worker_toggle,
    NAKAWARI_POSER_OT_unload_vram,
    NAKAWARI_POSER_OT_cancel,
    NAKAWARI_POSER_OT_apply_pose_from_image,
    NAKAWARI_POSER_OT_retarget_to_dolly,
    NAKAWARI_POSER_OT_pick_selected_range,
    NAKAWARI_POSER_OT_generate_inbetween,
    NAKAWARI_POSER_OT_undo_inbetween,
    NAKAWARI_POSER_PT_main_panel,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.nakawari_poser = PointerProperty(type=NakawariPoserSettings)


def unregister() -> None:
    get_client().stop()
    if hasattr(bpy.types.Scene, "nakawari_poser"):
        del bpy.types.Scene.nakawari_poser
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
