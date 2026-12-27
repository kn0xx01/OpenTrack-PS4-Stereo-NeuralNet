#pragma once

#include "options/options.hpp"
#include "stereo/stereo_frame_splitter.hpp"

#include <QString>

namespace ps4_stereo
{

struct Settings : options::opts
{
    // Capture
    options::value<QString> camera_name{ b, "camera-name", "" };
    // On by default: the mode asked for comes from the feed itself, so the user
    // never has to match the numbers against a driver dialog.
    options::value<bool> auto_mode{ b, "auto-mode", true };
    options::value<int> requested_width{ b, "requested-width", 2560 };
    options::value<int> requested_height{ b, "requested-height", 800 };
    options::value<int> requested_fps{ b, "requested-fps", 60 };
    options::value<bool> use_mjpeg{ b, "use-mjpeg", false };

    // Last mode the camera actually delivered. Automatic capture asks for it
    // again only for the same camera, and the dialog shows it while stopped.
    options::value<QString> detected_camera{ b, "detected-camera", "" };
    options::value<int> detected_width{ b, "detected-width", 0 };
    options::value<int> detected_height{ b, "detected-height", 0 };

    // Input mode: auto-detect Stereo SBS vs. Monocular (PSCam4Win single-eye or
    // any regular webcam), force Stereo, or force Monocular (including Left Eye
    // extraction from an SBS feed).
    options::value<InputMode> input_mode{ b, "input-mode", InputMode::Auto };

    // Composite frame layout
    options::value<CompositeLayout> layout{ b, "composite-layout", CompositeLayout::SideBySide };
    // Measured PS4 Camera composite feeds (2560x800 and 1280x400) deliver the
    // right eye in the first half.
    options::value<EyeOrder> eye_order{ b, "eye-order", EyeOrder::FirstIsRight };

    // Vision. There is no analysis resolution any more: the networks scale the
    // 4:3 crop straight to their own input. A stored "analysis-width" from an
    // older profile is simply never read.
    // The defaults are the values measured on this camera against a 6 x 8
    // checkerboard: 83.2 deg diagonal (74.0 x 50.4 deg) across the eye, 79.5 mm
    // between the lenses. A checked calibration profile (or built-in mode
    // profile) replaces them at run time anyway.
    options::value<double> eye_fov_deg{ b, "eye-fov-deg", 83.2 };
    options::value<double> min_score{ b, "min-score", 0.5 };
    // Four threads halves the pose network's wall time against two (2.0 ms/eye
    // versus 2.5 ms/eye measured), and the runtime no longer spins while waiting
    // between frames, so the extra threads are close to free when idle.
    options::value<int> num_threads{ b, "num-threads", 4 };
    options::value<QString> pose_model{ b, "pose-model", "head-pose-0.4-big-int8.onnx" };

    // Stereo geometry and fusion
    options::value<double> baseline_mm{ b, "baseline-mm", 79.5 };
    options::value<double> stereo_weight{ b, "stereo-weight", 0.6 };

    // Output
    // Network space X points away from the user, towards the camera, so a neck
    // joint behind the face is a negative forward offset. The old default of
    // +200 put the joint 200 mm in front of the face; a neck is behind it.
    options::value<double> offset_fwd_mm{ b, "offset-fwd-mm", -150.0 };
    options::value<double> offset_up_mm{ b, "offset-up-mm", 0.0 };
    options::value<double> offset_right_mm{ b, "offset-right-mm", 0.0 };
    options::value<double> smoothing{ b, "smoothing", 0.5 };

    // What is published while no frame finds a head. Off by default: holding
    // the last pose is what the tracker always did, and a view that moves on its
    // own is a surprise nobody asked for.
    options::value<bool> afk_enabled{ b, "afk-enabled", false };
    options::value<double> afk_timeout_s{ b, "afk-timeout-s", 5.0 };

    Settings() : opts("ps4-stereo-tracker") {}
};

} // namespace ps4_stereo
