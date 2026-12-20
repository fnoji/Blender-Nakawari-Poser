# Nakawari Poser

**English** | [日本語](README_JA.md)

A **Rigify-focused AI Pose Estimation & Non-Destructive Motion Inbetweening add-on** for Blender 4.2+ (Extension format).  
Directly from the 3D Viewport N-Panel (`Nakawari Poser` tab), you can estimate **full-body, wrist, finger, and camera poses from a single image** and generate **non-destructive inbetween or continuation motion** locally on your NVIDIA GPU.

---

## Key Features

### 1. Image Pose (Pose & Camera Estimation)
- Uses **SAM 3D Body** to estimate **full-body, wrist, and 15 finger joints** from clipboard images or image files and apply them directly to Rigify controls.
- Uses **GeoCalib** to estimate camera FoV and pitch/roll for automatic gravity alignment.
- **Floor Grounding & Stylized/High-Heel Support**: Grounds feet while preserving rest shoe/boot sole thickness and avoids unwanted twists on stylized or high-heeled Rigify characters.
- **Clipped Feet Handling**: For bust-up or knee-up images where feet are out of frame, choose between generating a natural standing lower body, keeping the current lower body, or using the raw AI estimate.
- **Camera Import & Dolly Camera Rig Retargeting**: Creates/updates a standard Blender camera (`AI_Pose_Camera`) matching estimated FoV, position, and roll, and transfers transform (including roll via `Camera_Offset`), lens, and DOF distance into an existing **Dolly / Crane Camera Rig** (supports multi-keyframe baking).

### 2. Inbetween (Non-Destructive Motion Inbetweening & Continuation)
- Uses **Kimodo (`nvidia/Kimodo-SOMA-RP-v1`)** to generate 30fps SOMA-30 motion across a target frame range and bake it onto Rigify controls.
- **Non-Destructive Workflow**:
  - Protects out-of-range animation and **all finger control keyframes** (`thumb.*`, `f_index.*`, etc.).
  - Tags AI-baked keys as `GENERATED`, allowing repeated overwrite regeneration without feeding previous AI frames back as constraints.
  - Automatically backs up the Action before each bake so you can restore it in one click with the **Undo** button.
- **Automatic Continuation Mode**: If the `End` frame has no user keyframe, end constraints are automatically dropped to naturally continue motion forward.
- **Timed Multi-Prompt**: Combine multiple English prompts across frames using `/` and frame numbers (e.g. `A person walks forward / 60: waves right hand happily`).
- **Foot Lock & Boundary Smoothing / Crossfade Merge**:
  - 2-stage **Foot Lock** suppresses foot sliding during stance phases and stationary holds.
  - **Smooth** (boundary relaxation) and **Merge In / Merge Out** (bidirectional C2 Smootherstep crossfade) seamlessly blend generated motion with surrounding manual or mocap animation.

---

## Requirements

| Item | Requirement |
|---|---|
| Blender | Blender 4.2 or later (tested on Blender 4.3) |
| OS | Windows 10 / 11 (x64) |
| GPU | NVIDIA CUDA GPU (8 GB+ VRAM recommended; LLM2Vec NF4 uses ~5.4 GB; SAM 3D Body and Kimodo automatically offload each other) |
| Setup Prerequisites | `git`, plus [`uv`](https://docs.astral.sh/uv/) (recommended) or system Python 3.10–3.12 |
| Target Rig | **Rigify** control rig (standard `torso` + `foot_ik.L`/`hand_ik.L` structure or `RIG-*` naming) |

---

## Installation & Initial Setup

### 1. Install the Add-on
1. Download the release ZIP (or ZIP this repository).
2. In Blender, go to `Edit` → `Preferences` → `Get Extensions` → top-right `▾` menu → `Install from Disk...` and select the ZIP file.
   - Alternatively, copy the files into `%APPDATA%\Blender Foundation\Blender\4.3\extensions\user_default\nakawari_poser\`.

### 2. Run Auto Setup
1. Open `Edit` → `Preferences` → `Add-ons` → `Nakawari Poser` (or expand `Environment & Setup` at the bottom of the `Nakawari Poser` N-Panel).
2. Configure optional fields if needed:
   - **AI Environment Root**: Directory for the dedicated Python 3.12 venv, models, and repositories (default: `~/.nakawari-ai`).
   - **SAM 3D Body Model Dir**: Optional custom path containing `model.ckpt` and `mhr_model.pt` (leave blank to use `<AI Environment Root>/models/sam3d_body`).
   - **Hugging Face Token (Optional)**: Only needed for automatic download of the gated `facebook/sam-3d-body-dinov3` weights (requires prior access approval on Hugging Face; leave blank if placed manually).
3. Click **Auto Setup AI Env** (`Auto Setup` in the N-Panel).
   - Automatically creates a dedicated Python 3.12 venv and installs CUDA PyTorch (`cu124` or `cu128` based on GPU compute capability), dependencies, `GeoCalib`, `Kimodo`, `sam-3d-body`, `Aero-Ex/KIMODO-Meta3_llm2vec_NF4`, and `nvidia/Kimodo-SOMA-RP-v1`.
   - Detailed logs are printed to Blender's System Console (`Window` → `Toggle System Console`).
4. Once `Venv: OK`, `SAM3D: OK`, and `Kimodo: OK` appear, you are ready to go.

> **Manual SAM 3D Body Model Placement**  
> Download the following 3 files from [`facebook/sam-3d-body-dinov3`](https://huggingface.co/facebook/sam-3d-body-dinov3) and place them into `<AI Environment Root>/models/sam3d_body/`:
> - `model.ckpt`
> - `model_config.yaml`
> - `mhr_model.pt` (located at `assets/mhr_model.pt` in the Hugging Face repo)

> **Safe Environment Reset**  
> **Reset Venv Only** (`Reset Venv`) deletes only the `venv/` directory while preserving downloaded `models/` and `repos/`.

---

## Usage

Open the 3D Viewport sidebar (`N` key) and select the **`Nakawari Poser`** tab.  
Leave `Rig` blank to auto-detect a Rigify control rig in the scene (or pick a specific rig manually if multiple armatures exist).

### Mode 1: `Image Pose` (Pose & Camera Estimation)

1. Select **`Image Pose`** at the top of the panel and move to the target frame.
2. Run either:
   - **Apply from Clipboard**: Estimates and applies a pose from a copied screenshot/image or an image file copied in File Explorer (`Ctrl+C`).
   - **File path → Apply**: Estimates and applies a pose from an image file on disk (PNG / JPG / WebP, etc.).
3. If multiple people are detected, adjust **`Person (of N)`** and re-apply to switch subjects.

#### Options (Image Pose)

| Option | Description |
|---|---|
| **Arms** (`IK` / `FK`) | Arm control mode after applying (both IK and FK controls are snapped so switching later stays aligned). |
| **Ground** (`Auto Both` / `Lowest` / `Off`) | Floor grounding mode. `Auto Both` (recommended) aligns standing balance, grounds both feet, and levels soles; `Lowest` grounds only the lowest foot; `Off` keeps raw height. |
| **Clipped** (`Natural Stand` / `Keep Current` / `Use Estimate`) | Lower-body behavior for bust-up / knee-up images where feet are out of frame. |
| **Cam Calib** | Enables GeoCalib FoV and camera pitch/roll estimation for gravity alignment. |
| **Hands** | Enables the Hand Decoder to apply wrists and all 15 finger joints. |
| **Level Spine** | Forces the spine upright for extreme high/low camera angles. |
| **Auto Key** | Automatically inserts keyframes at the current frame after applying. |
| **Import Camera** | Creates or updates a standard Blender camera (`AI_Pose_Camera`) matching estimated position, roll, and lens (`sensor_fit = VERTICAL` preserves vertical framing even for portrait images in 16:9 scenes). |

#### Retargeting to a Dolly Camera Rig
When `Import Camera` is enabled or a pose camera exists, the camera transfer box appears:
1. **Source Cam**: Standard camera to transfer from (auto-selects `AI_Pose_Camera` or active camera if blank).
2. **Dolly Rig**: Existing **Dolly / Crane Camera Rig** in the scene (picking the child `Dolly_Camera` automatically resolves its parent rig; a new rig is never auto-created).
3. Click **Transfer to Selected Dolly Rig** to transfer location, orientation, roll (`Camera_Offset`), lens, and DOF focus distance. If the source camera has 2+ keyframes, all keyframes are automatically baked.

---

### Mode 2: `Inbetween` (Non-Destructive Motion Inbetweening & Continuation)

1. Keyframe your start and end poses (or only the start pose for continuation; poses created with `Image Pose` work seamlessly).
2. Select **`Inbetween`** at the top of the panel.
3. Set **`Start`** and **`End`** frames.
   - Click the **keyframe icon (`Pick Range from Selected Keys`)** to fill Start/End from selected keyframes in the Dope Sheet / Action Editor.
   - Maximum sequence length per call is **300 frames at 30fps (10 seconds)** (including `Merge In` / `Merge Out` overlap).
4. Enter an English motion prompt or choose one from **Preset**.
   - **Timed Multi-Prompt Syntax**: Separate segments with `/` and prefix frame numbers with `frame:` to transition actions mid-clip.  
     Example: `A person walks forward / 60: waves right hand happily`
5. Click **Generate Inbetween**.
   - Re-run directly to iterate (previous `GENERATED` keys are automatically ignored as constraints), or click the **Undo** button beside it to restore the backed-up pre-generation Action.

#### Options (Inbetween)

| Option | Description |
|---|---|
| **Arms** (`Auto` / `IK` / `FK`) | Arm mode during baking. `Auto` (default) preserves the rig's existing FK/IK state and keys. |
| **Keys** (`User Keys` / `Endpoints` / `Start Only`) | Constraint mode:<br>- `User Keys`: Uses Start, manual middle keys, and End (if user-keyed); auto-continues if End has no user key.<br>- `Endpoints`: Uses Start and End only, overwriting inner frames.<br>- `Start Only`: Constrains Start only and ignores End to freely continue motion. |
| **Keep Ends** | Preserves Start/End keyframes and bakes inner frames only. |
| **Foot Lock** | 2-stage foot sliding suppression during stance phases and stationary holds. |
| **Steps** (default: `50`) | Diffusion denoising steps (10–100; ~50 offers a good balance of speed and quality). |
| **Step** (default: `2`) | Keyframe baking interval (1–4; automatically switches to 1-frame dense baking while the `root` bone is moving/rotating). |
| **Smooth** (default: `6`) | Boundary smoothing width in frames inside Start/End to ease into existing keyframes (`0` = off). |
| **Merge In** / **Merge Out** (default: `0`) | Overlap frames (0–60) before Start / after End to crossfade-merge generated motion with surrounding existing animation using C2 Smootherstep. |

---

### Worker & VRAM Management (`Environment & Setup`)

Expand **`Environment & Setup`** at the bottom of the panel to manage the background worker:
- **Start Worker / Stop Worker**: Manually start or stop the persistent Python 3.12 AI worker (starts automatically on demand).
- **Free VRAM**: Unloads resident AI models from GPU memory (helpful before rendering or running other GPU tools).
- **Auto Setup / Reset Venv**: Run automated environment setup or safely reset only `venv/`.

---

## Tips & Known Limitations

- **300-Frame Limit per Generation**: `Kimodo-SOMA-RP-v1` supports up to 300 frames at 30fps (10 seconds) per call, including `Merge In` / `Merge Out` overlap frames. Split longer animations into segments.
- **Finger Keyframes**: `Kimodo-SOMA-RP-v1` is a 30-joint body model and does not generate finger animation. Inbetween baking intentionally preserves all finger keyframes—author finger poses with **Image Pose (SAM 3D Body)** or manual keying.
- **Turning Prompts**: For 180° turns, prompting explicit stepping (e.g., `"A person takes small steps to turn around 180 degrees."`) produces cleaner foot placement than `"A person turns around smoothly."`.
- **Re-generating Over Previous Results**: Because AI-baked keys are tagged as `GENERATED`, you can tweak the prompt, seed, or options and click **Generate Inbetween** again directly without needing to undo first.

---

## Troubleshooting

- **`HF_HUB_OFFLINE=0` / `Cannot find an appropriate cached snapshot folder` error**:  
  This occurs when the local `llm2vec` folder exists (which activates offline mode) but the `nvidia/Kimodo-SOMA-RP-v1` snapshot is missing from the Hugging Face cache. Run **Auto Setup** once more to download and populate the missing cache.
- **Inspecting Detailed Setup or Inference Logs**:  
  Open Blender's System Console (`Window` → `Toggle System Console`) to view `[Nakawari Poser Setup]` and `[Nakawari Poser Worker]` output.
- **Corrupted Python Environment**:  
  Use **Reset Venv Only** (`Reset Venv`) in Preferences or the N-Panel footer to wipe only `venv/` while keeping downloaded `models/` and `repos/`, then run **Auto Setup** again.

---

## Credits & Third-Party Projects

Nakawari Poser integrates and relies on the following open projects and models (please review each project's license before commercial use):

- **[SAM 3D Body](https://github.com/facebookresearch/sam-3d-body)** (`facebook/sam-3d-body-dinov3`) — Single-image 3D body & hand pose estimation
- **[GeoCalib](https://github.com/cvg/GeoCalib)** — Single-image camera intrinsics and gravity calibration
- **[Kimodo](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1)** (`nvidia/Kimodo-SOMA-RP-v1`) — Text- and keyframe-conditioned 3D motion generation
- **[Aero-Ex/kimodo](https://github.com/Aero-Ex/kimodo)** & **[Aero-Ex/KIMODO-Meta3_llm2vec_NF4](https://huggingface.co/Aero-Ex/KIMODO-Meta3_llm2vec_NF4)** — Windows wheel and quantized local LLM2Vec encoder support

---

## License

This add-on is licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** — see the [LICENSE](LICENSE) file for details.  
Third-party AI models and dependencies downloaded during setup are subject to their respective licenses.

**Maintainer:** [fnoji](https://github.com/fnoji)
