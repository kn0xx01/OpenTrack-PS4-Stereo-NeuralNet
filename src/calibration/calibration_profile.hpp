#pragma once

#include "stereo/stereo_frame_splitter.hpp"

#include <string>

namespace ps4_stereo
{

// A pinhole camera with the usual five distortion terms, in pixels of the whole
// eye image. A calibration measures the whole half of the composite, so the 4:3
// working crop only moves the principal point; the crop origin is stored beside
// these numbers for that conversion.
struct EyeIntrinsics
{
    double fx = 0., fy = 0.;
    double cx = 0., cy = 0.;
    double k1 = 0., k2 = 0., p1 = 0., p2 = 0., k3 = 0.;

    bool valid(int image_width, int image_height) const;
};

// Right lens relative to the left one: a Rodrigues rotation vector in radians
// and a translation in millimetres. The length of the translation is the
// baseline, so the two cannot disagree.
struct StereoExtrinsics
{
    double rotation[3]{};
    double translation_mm[3]{};

    double baseline_mm() const;
    bool valid() const;
};

// The geometry a profile describes. A calibration only applies to the mode it
// was measured in: another resolution, crop or split is another camera.
struct CalibrationTarget
{
    int composite_width = 0, composite_height = 0;
    int eye_width = 0, eye_height = 0;
    int crop_width = 0, crop_height = 0;
    CompositeLayout layout = CompositeLayout::SideBySide;
    EyeOrder eye_order = EyeOrder::FirstIsLeft;
};

// One saved calibration: written by the calibration tool, read by the tracker.
// Plain text and versioned, so a file from another build is refused by version
// instead of being read with the wrong meaning.
struct CalibrationProfile
{
    static constexpr int format_version = 1;

    int version = format_version;
    std::string camera_name;
    CalibrationTarget target;
    // Origin of the 4:3 working crop inside the eye image; the same for both
    // eyes. The intrinsics above stay in whole-eye pixels.
    int crop_x = 0, crop_y = 0;
    int board_columns = 0, board_rows = 0;
    double board_square_mm = 0.;
    EyeIntrinsics left, right;
    StereoExtrinsics stereo;
    double rms_left_px = 0., rms_right_px = 0., rms_stereo_px = 0.;
    int pairs = 0;
    long long created_unix = 0;

    // Structural checks: sizes, ranges and finite numbers. An empty message
    // means the profile can be used. It does not say the profile fits the
    // current feed; use mismatch() for that.
    bool valid(std::string& error) const;

    // Why this profile does not describe `live`, or an empty string when it
    // does. A different composite size, eye size, crop, layout or eye order
    // invalidates it: each one moves where a pixel is in the camera.
    std::string mismatch(const CalibrationTarget& live) const;

    bool save(const std::string& path, std::string& error) const;
    bool load(const std::string& path, std::string& error);

    // One line for the dialog: pairs, baseline and the three RMS values.
    std::string describe() const;
};

// Built-in factory calibration measured on the PS4 Stereo Camera for standard
// composite modes (2560x800 and 1280x400 Side-by-Side). Used when no external
// per-user calibration file fits the live feed.
bool builtin_ps4_calibration_profile(const CalibrationTarget& live, CalibrationProfile& out);

// Built-in factory single-lens intrinsics for the PS4 Camera at 1280x800 or
// 640x400 when running monocular (PSCam4Win single-eye or Left Eye from SBS).
bool builtin_ps4_mono_intrinsics(int eye_width, int eye_height, EyeIntrinsics& out, std::string& description);

} // namespace ps4_stereo
