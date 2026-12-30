# OpenTrack PS4 Stereo NeuralNet

> **Experimental Concept Plugin:** This is an **experimental stereo head-tracking proof-of-concept plugin** for **OpenTrack 2026.1.0** (Windows x64). It explores dual-lens stereoscopic NeuralNet head tracking using the PlayStation 4 Camera's side-by-side stereo pair — fusing true binocular disparity with OpenTrack's built-in head-pose neural networks — while also supporting monocular single-camera / regular webcam operation.

---

## Overview

Traditional webcam head trackers estimate forward/back depth (`TZ`) solely from apparent head size, assuming every user's head is a fixed 200 mm across. **PS4 Stereo NeuralNet** uses both lenses of the PlayStation 4 Camera (`2560×800 @ 60 fps` side-by-side) to run OpenTrack's `head-localizer.onnx` and `head-pose-*.onnx` in parallel on both eyes, triangulate real metric distance from stereo disparity (`Z = f · B / d`), and blend it smoothly with head-size depth and confidence-weighted quaternion slerp rotation.

### Key Capabilities
* **Dual-Eye Precision-Weighted Stereo Fusion:** Parallel left/right inference using the pose model's own per-frame uncertainty tensors (`rotaxis_scales_tril` and `pos_size_scales_tril`) for inverse-variance weighting, disparity-based depth triangulation, cross-eye epipolar 2× smart-zoom recovery, low-light adaptive localizer lift, continuous subpixel patch cropping, and automatic eye-order swap recovery.
* **Auto / Stereo / Monocular Input Modes:**
  * **Auto (Stereo SBS / Single Camera)** *(default)* — automatically runs dual-eye stereo on wide side-by-side feeds (aspect ≥ 2.4:1 or PSCam4Win Side-by-side) and switches cleanly to single-eye monocular tracking on PSCam4Win single-lens feeds or **any regular webcam**.
  * **Stereo (Dual-Eye)** — always splits the incoming composite into two eyes (Side-by-side or Over-under).
  * **Monocular (Single / Left Eye)** — runs single-eye tracking at half CPU cost on a regular webcam, PSCam4Win single-eye view, or by extracting the Left Eye zero-copy directly out of a `2560×800` SBS feed without changing PSCam4Win.
* **Baked-In PS4 Camera Calibration:** Ships with measured checkerboard stereo & single-lens intrinsics for `2560×800` and `1280×400` PS4 Camera modes (zero manual calibration required out of the box), while automatically using the configured `Eye FOV` for non-PS4 webcams.
* **Adaptive Two-Pole One-Euro Filter with Uncertainty Spike Damping & Built-In Centering:** Low rest tremor with crisp motion response, self-calibrating attenuation on high-uncertainty blur/occlusion frames (zero lag penalty on crisp frames), and quaternion-relative centering (OpenTrack's global filter can be turned down or off).
* **Drop-In Native DLL:** No OpenCV dependency and no ONNX Runtime import library — dynamically loads the `onnxruntime.dll` and `head-*.onnx` models already shipped with OpenTrack 2026.1.0.

---

## PSCam4Win Requirement (for PS4 Camera)

> **Important:** Windows does not provide a native UVC webcam driver for the PlayStation 4 Camera. To use a **PS4 Camera** on Windows 11/10 with this plugin, you must install and run **[PSCam4Windows (PSCam4Win)](https://github.com/BumbleTree/PSCam4Windows)** (by BumbleTree) alongside a PS4-to-USB3 adapter. *(Regular UVC webcams do **not** require PSCam4Win.)*

### Recommended PSCam4Win Setup
1. Connect the PS4 Camera to a **USB 3.0** port (rear motherboard I/O recommended, avoid unpowered hubs).
2. Install and launch **`PSCam4WinTray.exe`** (verify it is running in the system tray before starting OpenTrack).
3. In the PSCam4Win settings window:
   * **For full Stereo 6-DoF tracking (recommended):** Set View to **Side-by-side**, resolution **`1280×400 @ 120 fps`** *(flagship accuracy & smoothness: `1.16 mm` raw Z std, `0.00 mm` in-game X/Z jitter, `0.01°` max in-game rest step)* or **`1280×400 @ 60 fps`** *(best stereo efficiency at `5.40%` CPU)* or **`2560×800 @ 60 fps`** *(maximum resolution)*, and leave **Split into two cameras** unchecked.
   * **For single-eye / shared webcam use:** You can set PSCam4Win View to **Left eye** / **Right eye** (`1280×800 @ 60 fps`), or enable **Split into two cameras** (`PS4 Camera (Left)` / `PS4 Camera (Right)`). With **Input mode = Auto**, this plugin automatically detects the single-lens feed and runs in monocular mode.
   * **Tip (no PSCam4Win switching needed for OpenTrack):** If you want to test Monocular vs. Stereo inside OpenTrack without touching PSCam4Win, leave PSCam4Win in **Side-by-side (`2560×800`)** and switch **Input mode** to **Monocular (Single / Left Eye)** — the plugin crops the left `1280×800` eye zero-copy and skips the second neural-network pass.

---

## Performance Statistics

Measured with the standalone benchmark (`self-test.exe --bench`) on Windows x64 using OpenTrack's shipped **ONNX Runtime 1.23.2** and `head-pose-0.4-big-int8.onnx` at **`2560×800`** (`1064×800` 4:3 working crop per eye):

### Per-Stage Frame Cost (4 Threads, Stereo `2560×800 @ 60 fps`)

| Pipeline Stage | Measured Cost | Notes |
| --- | --- | --- |
| Full-frame BGR → Gray conversion | **0.30 ms** | **0.00 ms** (skipped / viewed in place) for 1-channel frames; crops 4:3 before grayscale to skip ~17% side margins |
| 4:3 working crop (per eye) | **0.000 ms** | Zero-copy `ImageView` directly into frame buffer |
| Head localizer (`head-localizer.onnx`) | **1.57 ms** | Staggered 1 in 10 frames per eye (~0.31 ms/frame amortized; eliminates 4-inference spikes) |
| Head pose (`head-pose-0.4-big-int8.onnx`) | **2.02 ms / eye** | Cached `resize_area` column weights + fused float normalization |
| Preview thumbnails (both eyes, 20 Hz) | **0.14 ms** | `266×200` per eye; skipped automatically when OpenTrack window is minimized/hidden |
| **Dual-eye sequential total (`--bench`)** | **~4.05 ms** | **~24% of the 16.67 ms budget at 60 fps** *(live tracker runs both eyes concurrently on a persistent worker thread for even lower wall-clock latency)* |
| **Monocular mode (1 eye)** | **~2.0–2.3 ms** | Single ONNX session with full thread budget; right-eye thread stays idle |

### Thread Scaling & Idle CPU Usage

ONNX Runtime intra-op worker spin-waiting is disabled (`session.intra_op.allow_spinning = 0`), keeping idle CPU overhead low between camera frames:

| Threads | Localizer (1 eye) | Pose (1 eye) | Both Eyes Total | Idle CPU Usage (`--bench`) |
| --- | --- | --- | --- | --- |
| **1 thread** | 1.44 ms | 3.20 ms | 6.40 ms | 0% of one core |
| **2 threads** | 1.53 ms | 2.93 ms | 5.86 ms | 14% of one core |
| **4 threads** *(default)* | 1.57 ms | 2.02 ms | **4.05 ms** | 35% of one core |

---

## Tracking Accuracy & Calibration Measurements

### 1. Built-In PS4 Camera Stereo Calibration
Measured against a `7×9` (`6×8` inner corners, `20 mm` square) checkerboard in `ps4_measurements.md` and baked directly into `src/calibration/calibration_profile.cpp`:

| Mode | Views Used | Baseline | Focal Length (`fx` L / R) | Diagonal FOV | Lens Rotation | Reprojection RMS (L / Stereo / R) | Eye Order |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`2560×800 @ 60`** *(Session C)* | 39 | **79.47 mm** | `849.94` / `851.74 px` | **83.2°** (`74.0° × 50.4°`) | `0.436°` | **0.418 / 0.421 / 0.424 px** | Right eye first |
| **`1280×400 @ 60`** *(Session A)* | 33 | **79.57 mm** | `429.29` / `428.96 px` | **82.6°** (`73.4° × 49.9°`) | `0.833°` | **0.254 / 0.270 / 0.268 px** | Right eye first |

### 2. Tape-Measure Stereo Depth Verification (`2560×800`, Session C)

| True Distance (Tape) | Stereo Pair Measured | Disparity | Ratio | Relative Error |
| --- | --- | --- | --- | --- |
| **400 mm** | 404 mm | 167.2 px | 1.01× | **+1.0%** |
| **600 mm** | 578 mm | 117.0 px | 0.96× | **−3.7%** |
| **800 mm** | 740 mm | 91.4 px | 0.93× | **−7.5%** |

*(Board-size distance read `414 / 606 / 780 mm` across the same hand-held stations, indicating most of the ~4–7% delta was hand positioning angle rather than disparity error.)*

### 3. Live Multi-Mode CPU & Tracking Accuracy Matrix (Hardware Verified)
Measured apples-to-apples on **AMD Ryzen 7 7700X (8 cores / 16 threads)** with `head-pose-0.4-big-int8.onnx`, `4 threads`, neck `-150 / 0 / 0 mm`, and `cockpit_tester.py` guided 30-second sweeps (live 6-second process CPU averages for `opentrack.exe + PSCam4WinTray.exe`):

| Mode | Combined CPU (16T) | STILL RAW Yaw / Pitch / Roll | STILL RAW X / Z std | Game Stillness (Yaw / Pitch / Z) | Slow / Fast Yaw Jerk (p95) | Best For |
| --- | --- | --- | --- | --- | --- | --- |
| **`1280×800 @ 60` Mono** | `3.98%` *(0.64 thr)* | `0.385° / 0.487° / 0.233°` | `1.30 / 4.06 mm` | `0.209° / 0.368° / 0.44 mm` | `0.81°` / `1.12°` | Standard single-eye baseline |
| **`640×400 @ 120` Mono** | **`4.15%`** *(0.66 thr)* | `0.411° / 0.439° / 0.153°` | `1.01 / 1.70 mm` | `0.264° / 0.145° / 0.02 mm` | `0.45°` / **`0.65°`** | **Lowest CPU + smooth 120 Hz feel** |
| **`1280×400 @ 60` Stereo** | **`5.40%`** *(0.86 thr)* | `0.276° / 0.360° / 0.163°` | `0.84 / 2.04 mm` | `0.103° / 0.078° / 0.06 mm` | `0.58°` / `1.43°` | **Best Stereo efficiency (+1.25% CPU)** |
| **`1280×400 @ 120` Stereo** | `10.47%` *(1.68 thr)* | **`0.238° / 0.299° / 0.122°` ★** | **`0.65 / 1.16 mm` ★** | **`0.088° / 0.121° / 0.00 mm` ★** | **`0.33°` / `0.75°` ★** | **Flagship accuracy & smoothness** |

*(At rest with OpenTrack stopped, both `opentrack.exe` and `PSCam4WinTray.exe` use `0.00%` CPU. On `1280×400 @ 120` Stereo with Option B uncertainty spike damping, return-to-center raw yaw std measured `0.175°`, in-game yaw std `0.055°`, yaw drift `+0.02°`, max in-game rest yaw step `0.01°`, and in-game X/Z jitter `0.00 mm`. On `640×400 @ 120` Mono, return-to-center raw yaw std measured `0.266°`, in-game yaw std `0.077°`, and fast-turn raw jerk p95 `0.65°` at `151°/s`.)*

### 4. Automated Test Suite Verification
* **Self-test suite:** **672 / 672 checks passed, 0 failures** covering grayscale/stride safety, packed-frame subview cropping, continuous subpixel ROI resampling, low-light localizer lift, epipolar 2× smart-zoom projection, per-frame uncertainty precision-weighted fusion with EMA blend smoothing, uncertainty-aware `PoseFilter` spike damping, Auto/Stereo/Monocular feed classification, quaternion & pose math, close-range stereo convergence, undistortion round-trip, calibrated disparity, AFK idle-hold easing, and real ONNX model agreement against an independent NumPy/PIL reference on `640×480` and `1280×800` fixtures (box IoU > 0.8, center within 4 px, quaternion dot > 0.98).
* **Dialog smoke test:** Verified `opentrack-tracker-ps4-stereo.dll` loads, constructs, displays, and destroys its Qt 6 settings dialog cleanly.

---

## Experimental Status & Known Limitations

Because this is an **experimental stereo concept plugin**, keep the following caveats in mind:
* **Hardware validation status:** Automated build, unit tests (672 checks), dialog smoke test, and live PS4 Camera runs across `640×400@120` Mono, `1280×800@60` Mono, `1280×400@60` Stereo, `1280×400@120` Stereo, and `2560×800@60` Stereo have all been verified on Windows 11. Third-party UVC webcam compatibility in Auto/Monocular mode should still be confirmed on your specific webcam model.
* **No hardware exposure timestamps:** OpenTrack's `video::impl::camera` interface provides no capture timestamp or cancellable `get_frame()`, so processing cadence cannot measure driver-queue age.
* **Monocular depth is approximate:** When running on a single camera (or when one eye drops out), depth falls back to the apparent head-size cue (fixed 200 mm head reference) scaled by your configured `Eye FOV`. For non-PS4 webcams, set **Advanced → Eye FOV (diag)** to your webcam's diagonal FOV (typically `60°–78°`) for accurate translation scaling.
* **Windows x64 / OpenTrack 2026.1.0 ABI:** The prebuilt DLL targets OpenTrack 2026.1.0 (64-bit, Qt 6, ONNX Runtime ≥ 1.23). Other OpenTrack versions require rebuilding from source.

---

## Quick Installation (Prebuilt DLL)

### Requirements
* **OpenTrack 2026.1.0** (Windows x64) with its bundled `onnxruntime.dll` and `modules/models/head-localizer.onnx` + `head-pose-*.onnx` (shipped with OpenTrack's stock NeuralNet tracker).
* For PS4 Camera: **[PSCam4Win](https://github.com/BumbleTree/PSCam4Windows)** installed and running.

### Steps
1. Close **OpenTrack**.
2. Right-click **`install.cmd`** → **Run as administrator** (or manually copy `bin\opentrack-tracker-ps4-stereo.dll` into `C:\Program Files (x86)\opentrack\modules\`).
3. Launch OpenTrack and choose **PS4 Stereo NeuralNet** as your **Input** tracker.
4. Click the wrench icon next to the tracker:
   * Select your **Camera** (`PS4 Camera` or any regular webcam).
   * Leave **Input mode** on **Auto (Stereo SBS / Single Camera)** (or pick **Stereo** / **Monocular** manually).
   * Run **Quick Calibration…** (5-second stillness test) to auto-tune smoothing for your lighting.
5. Set OpenTrack's global **Filter** to low or **None** (the plugin already runs its own adaptive two-pole one-euro filter), press **Start**, and hit **Center**.

---

## Package Contents

```text
github_release/
├── README.md                              # This document
├── SHA256SUMS.txt                         # SHA-256 checksum for the compiled DLL
├── install.cmd                            # Windows installer (copies DLL to OpenTrack modules\)
├── CMakeLists.txt                         # OpenTrack module build definition (tracker-ps4-stereo)
├── module.cpp                             # OpenTrack otr_module entry stub
├── ps4-stereo-tracker.qrc                 # Embedded multi-resolution plugin icon resource
├── bin/
│   └── opentrack-tracker-ps4-stereo.dll   # Prebuilt Windows x64 OpenTrack 2026.1.0 plugin
├── ico_icons/                             # Multi-resolution icons (16×16 to 256×256)
├── src/
│   ├── calibration/                       # Built-in & file-based stereo/mono calibration profiles
│   ├── camera/                            # OpenTrack video wrapper & PSCam4Win registry detection
│   ├── image/                             # Zero-copy ImageView, BGR→Gray, cached area resize/crops
│   ├── neuralnet/                         # Runtime ONNX C API loader, HeadLocalizer, HeadPoseEstimator
│   ├── pose/                              # Quaternions, stereo fusion, two-pole one-euro filter, AFK hold
│   ├── stereo/                            # SBS/Over-Under splitter & Auto/Stereo/Monocular feed resolver
│   └── tracker/                           # Tracker loop, per-eye tracking state, Qt dialog & wizard
└── vendor/
    └── onnxruntime/include/               # Vendored ONNX Runtime C API headers (no .lib needed)
```

---

## Building from Source

### Prerequisites
* Windows x64, **MSVC 2022** (Build Tools or Visual Studio), **CMake ≥ 3.20**, **Ninja**
* **Qt 6** (MSVC x64) matching your OpenTrack build (tested with Qt 6.10.1)
* **OpenTrack 2026.1.0** source tree

### Build Steps
1. Copy the contents of this `github_release/` folder into an OpenTrack 2026.1.0 source checkout as:
   ```text
   <opentrack-2026.1.0>/tracker-ps4-stereo/
   ```
2. Configure OpenTrack with CMake/Ninja from an x64 Native Tools Command Prompt and build the single plugin target:
   ```bat
   cmake -S <opentrack-2026.1.0> -B build-msvc -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=<path-to-qt6-msvc2022_64>
   cmake --build build-msvc --target opentrack-tracker-ps4-stereo
   ```
3. Copy `build-msvc\tracker-ps4-stereo\opentrack-tracker-ps4-stereo.dll` into OpenTrack's `modules\` folder.

---

## Credits & Third-Party Components
* **OpenTrack** — Plugin API, video capture backend, and NeuralNet head models (`head-localizer.onnx`, `head-pose-*.onnx`).
* **ONNX Runtime** (MIT) — Loaded dynamically at runtime from OpenTrack's `modules\onnxruntime.dll`.
* **[PSCam4Windows (PSCam4Win)](https://github.com/BumbleTree/PSCam4Windows)** — Third-party Windows driver and virtual webcam host required for using the PlayStation 4 Camera on Windows.
