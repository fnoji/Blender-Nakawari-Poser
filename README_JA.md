# Nakawari Poser

[English](README.md) | **日本語**

Blender 4.2+（Extension 形式）向けの **Rigify 専用 AI ポーズ推定 ＆ 非破壊モーション中割り（インビトウィーン）アドオン** です。  
3D ビューポートの N パネル（`Nakawari Poser` タブ）から、**1 枚の画像からの全身・指・カメラ推定** と **キーフレーム間の自然な中割り／続きモーション生成** をローカル GPU 上で完結できます。

---

## 主な機能

### 1. Image Pose（画像からのポーズ・カメラ推定）
- **SAM 3D Body** により、クリップボードまたは画像ファイルから **全身・手首・指 15 関節** のポーズを推定して Rigify コントローラへ適用します。
- **GeoCalib** による焦点距離（FoV）およびカメラ傾き（Pitch / Roll）推定で重力軸へ自動整列します。
- **床接地 ＆ 頭身・ヒール対応**: レストポーズの靴底／ブーツ底の高さを保ったまま両足または最下点を接地し、ハイヒールやデフォルメ頭身の Rigify キャラにも対応します。
- **バストアップ／ニーアップ対策（Clipped Feet）**: 足が画面外に切れている画像でも、自然な立ち下半身の補完・現在の下半身の維持・AI 推定そのままの適用から選択できます。
- **カメラ作成 ＆ Dolly Camera Rig リターゲット**: 推定カメラを標準 Blender カメラ（`AI_Pose_Camera`）として生成し、さらに既存の **Dolly / Crane Camera Rig** へロール角や焦点距離を含めて転送できます（アニメーション付きカメラの全キーフレーム一括転写にも対応）。

### 2. Inbetween（非破壊モーション中割り・続き生成）
- **Kimodo (`nvidia/Kimodo-SOMA-RP-v1`)** を使い、指定フレーム範囲の中割りモーション（30fps SOMA-30）を生成して Rigify へベイクします。
- **非破壊ワークフロー**:
  - 範囲外の既存キーフレームや、**指コントローラ（`thumb.*`, `f_index.*` 等）のキーフレームは保護**されます。
  - AI 生成キーには `GENERATED` タグを自動付与するため、Undo せずに何度でも同じ範囲を再生成できます。
  - 実行直前の Action を自動バックアップしており、ワンクリックの **Undo** ボタンで即座に復元できます。
- **自動続き生成（Continuation）**: `End` フレームに手動キーが存在しない場合、終端拘束を自動で解除してモーションの続きを自然に生成します。
- **タイム指定マルチプロンプト**: `/` とフレーム番号で区間ごとの英語プロンプトを切り替えられます（例: `A person walks forward / 60: waves right hand happily`）。
- **Foot Lock ＆ 境界スムージング／クロスフェード合成**:
  - 接地中の足滑りや静止時のドリフトを 2 段階で抑制します（`Foot Lock`）。
  - `Smooth`（境界自動平滑）や `Merge In` / `Merge Out`（前後既存アニメーションとの双方向クロスフェード合成）で、手付け・モーキャップの前後モーションと滑らかに繋げられます。

---

## 動作環境

| 項目 | 要件 |
|---|---|
| Blender | Blender 4.2 以上（Blender 4.3 で動作確認済み） |
| OS | Windows 10 / 11 (64-bit) |
| GPU | NVIDIA CUDA 対応 GPU（VRAM 8GB 以上推奨 / LLM2Vec NF4 が約 5.4GB 使用。SAM 3D Body と Kimodo は自動で相互退避します） |
| セットアップ前提 | `git`、および [`uv`](https://docs.astral.sh/uv/)（推奨）またはシステム Python 3.10〜3.12 |
| 対象リグ | **Rigify** コントロールリグ（`torso` + `foot_ik.L` / `hand_ik.L` 構成、または `RIG-*` 命名のアーマチュア） |

---

## インストール ＆ 初期セットアップ

### 1. アドオンの導入
1. Releases（またはこのリポジトリの ZIP）を入手します。
2. Blender を開き、`Edit` → `Preferences` → `Get Extensions` → 右上の `▾` → `Install from Disk...` から ZIP を選択してインストールします。
   - 手動配置の場合は、`%APPDATA%\Blender Foundation\Blender\4.3\extensions\user_default\nakawari_poser\` に展開してください。

### 2. AI 環境の自動セットアップ（Auto Setup）
1. `Edit` → `Preferences` → `Add-ons` → `Nakawari Poser` を開きます（3D ビューポート N パネルの `Nakawari Poser` タブ下部 `Environment & Setup` からも実行可能です）。
2. 必要に応じて以下を設定します。
   - **AI Environment Root**: 専用 Python 3.12 venv・モデル・リポジトリの保存先（既定: `~/.nakawari-ai`）
   - **SAM 3D Body Model Dir**: `model.ckpt` / `mhr_model.pt` を別フォルダに置いている場合のみ指定（空欄で `<AI Environment Root>/models/sam3d_body` を使用）
   - **Hugging Face Token (Optional)**: `facebook/sam-3d-body-dinov3` を自動ダウンロードする場合のみ入力（事前に Hugging Face 上でアクセス申請・承認が必要です。手動配置済みの場合は空欄で構いません）
3. **Auto Setup AI Env**（パネル内では **Auto Setup**）をクリックします。
   - バックグラウンドで専用 Python 3.12 venv の構築、CUDA 版 PyTorch（GPU の Compute Capability に応じて `cu124` / `cu128` を自動選択）、依存パッケージ、`GeoCalib`、`Kimodo`、`sam-3d-body` リポジトリ、`Aero-Ex/KIMODO-Meta3_llm2vec_NF4`、`nvidia/Kimodo-SOMA-RP-v1` の取得が自動実行されます。
   - 進捗はパネルおよび Blender の System Console（`Window` → `Toggle System Console`）で確認できます。
4. 完了後、`Venv: OK` / `SAM3D: OK` / `Kimodo: OK` になれば準備完了です。

> **SAM 3D Body モデルを手動配置する場合**  
> Hugging Face の [`facebook/sam-3d-body-dinov3`](https://huggingface.co/facebook/sam-3d-body-dinov3) から以下 3 ファイルを `<AI Environment Root>/models/sam3d_body/` へ配置してください。
> - `model.ckpt`
> - `model_config.yaml`
> - `mhr_model.pt`（リポジトリ内の `assets/mhr_model.pt`）

> **環境が壊れた場合の安全リセット**  
> **Reset Venv Only**（`Reset Venv`）を実行すると、ダウンロード済みの `models/` や `repos/` を残したまま `venv/` だけを削除して再構築できます。

---

## 使い方

3D ビューポートの右サイドバー（`N` キー）から **`Nakawari Poser`** タブを開きます。  
上部の `Rig` を空欄にしておくと、アクティブまたはシーン内の Rigify リグを自動検出します（複数リグがある場合は明示指定してください）。

### モード 1: `Image Pose`（画像からポーズ・カメラ推定）

1. タブ上部で **`Image Pose`** を選択し、適用したいフレームへ移動します。
2. 以下のいずれかで実行します。
   - **Apply from Clipboard**: スクリーンショットやブラウザでコピーした画像、エクスプローラで `Ctrl+C` した画像ファイルから直接推定・適用します。
   - **画像ファイル指定 → Apply**: 任意の画像ファイル（PNG / JPG / WebP 等）を指定して適用します。
3. 複数人が写っている場合は、適用後に表示される **`Person (of N)`** で対象人物を切り替えて再実行できます。

#### オプション一覧（Image Pose）

| 項目 | 説明 |
|---|---|
| **Arms** (`IK` / `FK`) | 適用後の腕の制御モード（IK・FK 双方へスナップ済みのため、後から切り替えても姿勢が崩れません） |
| **Ground** (`Auto Both` / `Lowest` / `Off`) | 床接地モード。`Auto Both`（推奨）は重心バランス補正・両足接地・足裏水平化を行い、`Lowest` は最下点のみ接地、`Off` は推定高さを維持します |
| **Clipped** (`Natural Stand` / `Keep Current` / `Use Estimate`) | 足が画面外に切れたバストアップ／ニーアップ画像での下半身処理 |
| **Cam Calib** | GeoCalib による画角・カメラ Pitch/Roll 推定と重力整列の ON/OFF |
| **Hands** | Hand Decoder を有効にし、手首と指 15 関節のポーズを適用 |
| **Level Spine** | 極端なハイアングル／ローアングル画像で背骨の傾きを強制的に水平化 |
| **Auto Key** | ポーズ適用時に現在フレームへ自動でキーフレームを挿入 |
| **Import Camera** | 推定したカメラ位置・ロール・焦点距離を標準カメラ（`AI_Pose_Camera`）として作成／更新（`sensor_fit = VERTICAL` のため縦長画像でも 16:9 シーンで縦フレーミングが一致します） |

#### Dolly Camera Rig への転送（リターゲット）
`Import Camera` を ON にするかカメラが存在すると、カメラ転送パネルが表示されます。
1. **Source Cam**: 転送元の通常カメラを指定（空欄時は `AI_Pose_Camera` やアクティブカメラを自動選択）。
2. **Dolly Rig**: 転送先となるシーン内の既存 **Dolly / Crane Camera Rig** を選択（子カメラの `Dolly_Camera` をスポイトで選んでも親リグへ自動解決されます。新規リグの自動生成は行いません）。
3. **Transfer to Selected Dolly Rig** をクリックすると、位置・向き・ロール角（`Camera_Offset`）・焦点距離・DOF 距離を誤差なく転写します（転送元カメラに 2 フレーム以上のキーがある場合は全キーフレームを一括ベイクします）。

---

### モード 2: `Inbetween`（非破壊モーション中割り・続き生成）

1. 開始フレームと終了フレーム（または開始フレームのみ）にポーズのキーフレームを打ちます（`Image Pose` で作成したキーをそのまま使えます）。
2. タブ上部で **`Inbetween`** を選択します。
3. **`Start`** / **`End`** に生成範囲を設定します。
   - 右端の **キーフレームアイコン（Pick Range from Selected Keys）** を押すと、Dope Sheet / Action Editor で選択中のキーフレーム範囲を自動入力できます。
   - 1 回の生成上限は **30fps 換算で 300 フレーム（10 秒）** です（`Merge In` / `Merge Out` を含む全体長）。
4. 英語のモーションプロンプトを入力するか、下の **Preset** から選択します。
   - **区間プロンプト記法**: `/` で区切り、先頭に `フレーム番号:` を付けることで途中から動作を切り替えられます。  
     例: `A person walks forward / 60: waves right hand happily`
5. **Generate Inbetween** をクリックします。
   - やり直したい場合はそのまま再実行（既存の `GENERATED` キーは自動無視されます）するか、右隣の **Undo（戻す）ボタン** で生成直前の Action に復元できます。

#### オプション一覧（Inbetween）

| 項目 | 説明 |
|---|---|
| **Arms** (`Auto` / `IK` / `FK`) | ベイク時の腕モード。`Auto`（既定）はリグ既存の FK/IK 状態と既存キーを自動維持します |
| **Keys** (`User Keys` / `Endpoints` / `Start Only`) | 生成時のキーフレーム拘束方法。<br>- `User Keys`: Start・途中の手動キー・End（手動キーがある場合）を拘束。End に手動キーが無ければ自動で続き生成になります<br>- `Endpoints`: Start と End のみを拘束し、内側のキーは上書き<br>- `Start Only`: Start のみ拘束して End を無視し、自由に続きモーションを生成 |
| **Keep Ends** | `Start` / `End` の既存キーフレームを保護し、内側のフレームのみベイクします |
| **Foot Lock** | 静止ホールドや接地フェーズの足滑り・ドリフトを 2 段階で自動抑制します |
| **Steps** (既定: `50`) | 拡散モデルの推論ステップ数（10〜100。50 前後が速度と品質のバランス良好） |
| **Step** (既定: `2`) | ベイクするキーフレーム間隔（1〜4。`root` ボーンが移動／回転している区間は自動で 1F 密ベイクに切り替わります） |
| **Smooth** (既定: `6`) | `Start` / `End` 境界内側の AI キーを既存キーへ滑らかに馴染ませるフレーム幅（`0` で無効） |
| **Merge In** / **Merge Out** (既定: `0`) | `Start` より前／`End` より後に既存アニメーションがある場合、指定フレーム数（最大 60F）だけオーバーラップさせて C2 Smootherstep で双方向クロスフェード合成します |

---

### ワーカー管理 ＆ VRAM 解放（`Environment & Setup`）

パネル下部の **`Environment & Setup`** を展開すると以下を操作できます。
- **Start Worker / Stop Worker**: 常駐 Python 3.12 AI ワーカーの手動起動／停止（通常は実行時に自動起動します）。
- **Free VRAM**: 常駐しているモデルを GPU メモリからアンロードして VRAM を解放します（別ツールでレンダリングや動画生成を行う前に便利です）。
- **Auto Setup / Reset Venv**: 環境構築と venv 単体の安全リセット。

---

## Tips ＆ 既知の仕様

- **1 回の生成上限は 300F（@30fps / 10 秒）**: `Merge In` / `Merge Out` のオーバーラップ分を含めて 300F 以内に収めてください。長いカットは区間を分けて生成します。
- **指キーフレームの扱い**: `Kimodo-SOMA-RP-v1` は全身 30 関節モデルのため指モーションは生成しません。中割りベイク時は指ボーンのキーを保護する仕様になっているため、指のポーズ付けは **Image Pose（SAM 3D Body）** または手付けで行ってください。
- **ターン動作のプロンプトのコツ**: 180° ターン等で足の追従が甘い場合は、`"A person turns around smoothly."` よりも `"A person takes small steps to turn around 180 degrees."` のようにステップを明記すると自然になりやすいです。
- **やり直しと再生成**: AI が生成したキーには `GENERATED` タグが付くため、プロンプトや設定を変えてそのまま **Generate Inbetween** を再実行するだけで前回の AI キーを無視して上書き再生成できます。

---

## トラブルシューティング

- **`HF_HUB_OFFLINE=0` / `Cannot find an appropriate cached snapshot folder` エラーが出る場合**:  
  ローカルに `llm2vec` フォルダがある状態（オフライン強制が有効）で、Hugging Face キャッシュ側に `nvidia/Kimodo-SOMA-RP-v1` が未取得だと発生します。**Auto Setup** を再度実行すると不足キャッシュがダウンロードされ解消します。
- **詳細なログを確認したい場合**:  
  Blender のメニューから `Window` → `Toggle System Console` を開くと、`[Nakawari Poser Setup]` / `[Nakawari Poser Worker]` の詳細ログを確認できます。
- **仮想環境（venv）だけ作り直したい場合**:  
  Preferences またはパネル下部の **Reset Venv Only**（`Reset Venv`）を使うと、ダウンロード済みの `models/` や `repos/` を残したまま `venv/` のみを削除して **Auto Setup** で再構築できます。

---

## クレジット ＆ 外部プロジェクト

本アドオンは以下のオープンソースプロジェクトおよびモデルを利用しています（商用利用等の条件は各プロジェクト・モデルのライセンスに従ってください）。

- **[SAM 3D Body](https://github.com/facebookresearch/sam-3d-body)** (`facebook/sam-3d-body-dinov3`) — 単一画像からの 3D 全身・手ポーズ推定
- **[GeoCalib](https://github.com/cvg/GeoCalib)** — 単一画像からのカメラ画角・重力方向推定
- **[Kimodo](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1)** (`nvidia/Kimodo-SOMA-RP-v1`) — テキスト・キーフレーム拘束 3D モーション生成
- **[Aero-Ex/kimodo](https://github.com/Aero-Ex/kimodo)** / **[Aero-Ex/KIMODO-Meta3_llm2vec_NF4](https://huggingface.co/Aero-Ex/KIMODO-Meta3_llm2vec_NF4)** — Windows 向けビルドおよび量子化ローカル LLM2Vec エンコーダ

---

## ライセンス

本アドオンは **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** のもとで公開されています。詳細は [LICENSE](LICENSE) を参照してください。  
セットアップ時に外部から取得される AI モデルおよび依存ライブラリについては、各提供元のライセンスが適用されます。

**Maintainer:** [fnoji](https://github.com/fnoji)
