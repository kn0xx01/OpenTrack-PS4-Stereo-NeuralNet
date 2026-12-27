#include "calibration/calibration_profile.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace ps4_stereo
{
namespace
{

constexpr const char* magic = "ps4-stereo-calibration";

bool finite(double value) { return std::isfinite(value); }

const char* layout_token(CompositeLayout layout)
{
    return layout == CompositeLayout::OverUnder ? "over-under" : "side-by-side";
}

const char* order_token(EyeOrder order)
{
    return order == EyeOrder::FirstIsRight ? "first-is-right" : "first-is-left";
}

bool parse_layout(const std::string& token, CompositeLayout& layout)
{
    if (token == "side-by-side")
    {
        layout = CompositeLayout::SideBySide;
        return true;
    }
    if (token == "over-under")
    {
        layout = CompositeLayout::OverUnder;
        return true;
    }
    return false;
}

bool parse_order(const std::string& token, EyeOrder& order)
{
    if (token == "first-is-left")
    {
        order = EyeOrder::FirstIsLeft;
        return true;
    }
    if (token == "first-is-right")
    {
        order = EyeOrder::FirstIsRight;
        return true;
    }
    return false;
}

// A key line that does not parse means the file is damaged or was written by
// something else. Guessing at the rest would turn a broken calibration into a
// wrong one, which is worse than refusing it.
bool fail(std::string& error, const std::string& path, const std::string& key)
{
    error = path + " ends or breaks in the middle of the \"" + key + "\" line.";
    return false;
}

} // namespace

bool EyeIntrinsics::valid(int image_width, int image_height) const
{
    if (!finite(fx) || !finite(fy) || !finite(cx) || !finite(cy)) return false;
    if (!finite(k1) || !finite(k2) || !finite(p1) || !finite(p2) || !finite(k3)) return false;
    if (!(fx > 1.) || !(fy > 1.)) return false;
    if (!(cx > 0. && cx < double(image_width))) return false;
    if (!(cy > 0. && cy < double(image_height))) return false;
    // The PS4 lenses are mild wide angle; a radial term larger than this is a
    // solver that diverged, not a lens.
    if (std::fabs(k1) > 5. || std::fabs(k2) > 5. || std::fabs(k3) > 5.) return false;
    if (std::fabs(p1) > 1. || std::fabs(p2) > 1.) return false;
    return true;
}

double StereoExtrinsics::baseline_mm() const
{
    return std::sqrt(translation_mm[0] * translation_mm[0] + translation_mm[1] * translation_mm[1]
                     + translation_mm[2] * translation_mm[2]);
}

bool StereoExtrinsics::valid() const
{
    for (int i = 0; i < 3; ++i)
        if (!finite(rotation[i]) || !finite(translation_mm[i])) return false;

    const double baseline = baseline_mm();
    if (!(baseline > 1. && baseline < 1000.)) return false;

    // A lens pair is parallel within a degree or two. A large rotation is not a
    // calibrated stereo rig.
    const double angle = std::sqrt(rotation[0] * rotation[0] + rotation[1] * rotation[1]
                                   + rotation[2] * rotation[2]);
    return finite(angle) && angle < 0.5;
}

bool CalibrationProfile::valid(std::string& error) const
{
    error.clear();
    if (version != format_version)
    {
        error = "the profile has format version " + std::to_string(version) + ", this build reads "
              + std::to_string(format_version) + ".";
        return false;
    }

    const CalibrationTarget& t = target;
    if (t.composite_width <= 0 || t.composite_height <= 0)
    {
        error = "the composite size is missing.";
        return false;
    }
    if (t.eye_width <= 0 || t.eye_height <= 0)
    {
        error = "the eye size is missing.";
        return false;
    }
    if (t.eye_width > t.composite_width || t.eye_height > t.composite_height)
    {
        error = "an eye is larger than the composite frame.";
        return false;
    }
    if (t.crop_width <= 0 || t.crop_height <= 0 || crop_x < 0 || crop_y < 0
        || crop_x + t.crop_width > t.eye_width || crop_y + t.crop_height > t.eye_height)
    {
        error = "the working crop does not fit inside the eye image.";
        return false;
    }
    if (t.layout != CompositeLayout::SideBySide && t.layout != CompositeLayout::OverUnder)
    {
        error = "the layout is not one this build knows.";
        return false;
    }
    if (t.eye_order != EyeOrder::FirstIsLeft && t.eye_order != EyeOrder::FirstIsRight)
    {
        error = "the eye order is not one this build knows.";
        return false;
    }
    if (board_columns <= 1 || board_columns > 40 || board_rows <= 1 || board_rows > 40)
    {
        error = "the board has no usable corner count.";
        return false;
    }
    if (!finite(board_square_mm) || !(board_square_mm > 1. && board_square_mm < 1000.))
    {
        error = "the board square size is missing.";
        return false;
    }
    if (!left.valid(t.eye_width, t.eye_height))
    {
        error = "the left eye intrinsics are not a usable camera.";
        return false;
    }
    if (!right.valid(t.eye_width, t.eye_height))
    {
        error = "the right eye intrinsics are not a usable camera.";
        return false;
    }
    if (!stereo.valid())
    {
        error = "the stereo translation is not a usable baseline.";
        return false;
    }
    if (!finite(rms_left_px) || !finite(rms_right_px) || !finite(rms_stereo_px) || rms_left_px < 0.
        || rms_right_px < 0. || rms_stereo_px < 0. || rms_left_px > 20. || rms_right_px > 20.
        || rms_stereo_px > 20.)
    {
        error = "the reprojection error is missing or not believable.";
        return false;
    }
    if (pairs < 2)
    {
        error = "the profile was solved from fewer than two board views.";
        return false;
    }
    if (created_unix < 0)
    {
        error = "the creation time is missing.";
        return false;
    }
    return true;
}

std::string CalibrationProfile::mismatch(const CalibrationTarget& live) const
{
    char text[256];

    if (target.composite_width != live.composite_width || target.composite_height != live.composite_height)
    {
        std::snprintf(text, sizeof text, "the profile was measured at %dx%d and this feed is %dx%d",
                      target.composite_width, target.composite_height, live.composite_width,
                      live.composite_height);
        return text;
    }
    if (target.eye_width != live.eye_width || target.eye_height != live.eye_height)
    {
        std::snprintf(text, sizeof text, "the profile was measured with %dx%d eye images and this feed has %dx%d",
                      target.eye_width, target.eye_height, live.eye_width, live.eye_height);
        return text;
    }
    if (target.crop_width != live.crop_width || target.crop_height != live.crop_height)
    {
        std::snprintf(text, sizeof text, "the profile was measured on a %dx%d working crop and this feed crops %dx%d",
                      target.crop_width, target.crop_height, live.crop_width, live.crop_height);
        return text;
    }
    if (target.layout != live.layout)
        return std::string("the profile was measured as ") + layout_token(target.layout)
             + " and this feed is " + layout_token(live.layout);

    if (target.eye_order != live.eye_order)
        return std::string("the profile was measured with the ") + order_token(target.eye_order)
             + " split and this feed has " + order_token(live.eye_order);

    return std::string();
}

bool CalibrationProfile::save(const std::string& path, std::string& error) const
{
    error.clear();
    std::string why;
    if (!valid(why))
    {
        error = "this calibration is not complete: " + why;
        return false;
    }

    std::error_code ec;
    const std::filesystem::path target_path(path);
    if (target_path.has_parent_path())
        std::filesystem::create_directories(target_path.parent_path(), ec);

    // Written beside the profile and then renamed over it, so a crash or a full
    // disk cannot leave half a calibration where a whole one used to be.
    const std::string temporary = path + ".tmp";
    std::ofstream file(temporary, std::ios::trunc);
    if (!file)
    {
        error = "could not open " + temporary + " for writing.";
        return false;
    }

    file.precision(17);
    file << magic << ' ' << format_version << '\n';
    file << "created " << created_unix << '\n';
    file << "camera " << camera_name << '\n';
    file << "composite " << target.composite_width << ' ' << target.composite_height << '\n';
    file << "eye " << target.eye_width << ' ' << target.eye_height << '\n';
    file << "crop " << crop_x << ' ' << crop_y << ' ' << target.crop_width << ' ' << target.crop_height << '\n';
    file << "layout " << layout_token(target.layout) << '\n';
    file << "eye-order " << order_token(target.eye_order) << '\n';
    file << "board " << board_columns << ' ' << board_rows << ' ' << board_square_mm << '\n';

    auto eye_line = [&file](const char* name, const EyeIntrinsics& eye) {
        file << name << ' ' << eye.fx << ' ' << eye.fy << ' ' << eye.cx << ' ' << eye.cy << ' ' << eye.k1 << ' '
             << eye.k2 << ' ' << eye.p1 << ' ' << eye.p2 << ' ' << eye.k3 << '\n';
    };
    eye_line("left", left);
    eye_line("right", right);

    file << "stereo " << stereo.rotation[0] << ' ' << stereo.rotation[1] << ' ' << stereo.rotation[2] << ' '
         << stereo.translation_mm[0] << ' ' << stereo.translation_mm[1] << ' ' << stereo.translation_mm[2]
         << '\n';
    file << "rms " << rms_left_px << ' ' << rms_right_px << ' ' << rms_stereo_px << '\n';
    file << "pairs " << pairs << '\n';

    file.close();
    if (!file)
    {
        error = "could not write " + temporary + ".";
        std::filesystem::remove(temporary, ec);
        return false;
    }

    std::filesystem::rename(temporary, path, ec);
    if (ec)
    {
        // Some filesystems refuse to rename onto an existing file. Replace it
        // explicitly, then try again.
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
        std::filesystem::rename(temporary, path, ec);
        if (ec)
        {
            error = "could not replace " + path + ".";
            std::filesystem::remove(temporary, ignored);
            return false;
        }
    }
    return true;
}

bool CalibrationProfile::load(const std::string& path, std::string& error)
{
    *this = {};
    error.clear();

    std::ifstream file(path);
    if (!file)
    {
        error = "could not open " + path + ".";
        return false;
    }

    std::string magic_read;
    int version_read = 0;
    if (!(file >> magic_read >> version_read) || magic_read != magic)
    {
        error = path + " is not a PS4 stereo calibration profile.";
        return false;
    }
    if (version_read != format_version)
    {
        error = path + " was written as format version " + std::to_string(version_read) + "; this build reads "
              + std::to_string(format_version) + ". Run the calibration again.";
        return false;
    }
    version = version_read;

    std::string key;
    while (file >> key)
    {
        if (key == "camera")
        {
            std::string rest;
            std::getline(file, rest);
            const size_t first = rest.find_first_not_of(" \t");
            camera_name = first == std::string::npos ? std::string() : rest.substr(first);
        }
        else if (key == "created")
        {
            if (!(file >> created_unix)) return fail(error, path, key);
        }
        else if (key == "composite")
        {
            if (!(file >> target.composite_width >> target.composite_height)) return fail(error, path, key);
        }
        else if (key == "eye")
        {
            if (!(file >> target.eye_width >> target.eye_height)) return fail(error, path, key);
        }
        else if (key == "crop")
        {
            if (!(file >> crop_x >> crop_y >> target.crop_width >> target.crop_height))
                return fail(error, path, key);
        }
        else if (key == "layout")
        {
            std::string token;
            if (!(file >> token) || !parse_layout(token, target.layout)) return fail(error, path, key);
        }
        else if (key == "eye-order")
        {
            std::string token;
            if (!(file >> token) || !parse_order(token, target.eye_order)) return fail(error, path, key);
        }
        else if (key == "board")
        {
            if (!(file >> board_columns >> board_rows >> board_square_mm)) return fail(error, path, key);
        }
        else if (key == "left" || key == "right")
        {
            EyeIntrinsics eye;
            if (!(file >> eye.fx >> eye.fy >> eye.cx >> eye.cy >> eye.k1 >> eye.k2 >> eye.p1 >> eye.p2 >> eye.k3))
                return fail(error, path, key);
            (key == "left" ? left : right) = eye;
        }
        else if (key == "stereo")
        {
            if (!(file >> stereo.rotation[0] >> stereo.rotation[1] >> stereo.rotation[2]
                      >> stereo.translation_mm[0] >> stereo.translation_mm[1] >> stereo.translation_mm[2]))
                return fail(error, path, key);
        }
        else if (key == "rms")
        {
            if (!(file >> rms_left_px >> rms_right_px >> rms_stereo_px)) return fail(error, path, key);
        }
        else if (key == "pairs")
        {
            if (!(file >> pairs)) return fail(error, path, key);
        }
        else
        {
            // A key this build does not know: skip its line rather than guess.
            std::string rest;
            std::getline(file, rest);
        }
    }

    std::string why;
    if (!valid(why))
    {
        *this = {};
        error = path + " is not a usable calibration: " + why;
        return false;
    }
    return true;
}

std::string CalibrationProfile::describe() const
{
    char text[192];
    std::snprintf(text, sizeof text, "%d pairs, baseline %.1f mm, RMS %.2f / %.2f / %.2f px", pairs,
                  stereo.baseline_mm(), rms_left_px, rms_right_px, rms_stereo_px);
    return text;
}

bool builtin_ps4_calibration_profile(const CalibrationTarget& live, CalibrationProfile& out)
{
    out = {};
    if (live.layout != CompositeLayout::SideBySide) return false;

    if (live.composite_width == 2560 && live.composite_height == 800 && live.eye_width == 1280
        && live.eye_height == 800 && live.crop_width == 1064 && live.crop_height == 800)
    {
        // Session C (ps4_measurements.md): 39 views, 2560x800@60, RMS 0.42 px.
        out.version = CalibrationProfile::format_version;
        out.camera_name = "PS4 Camera (built-in)";
        out.target = live;
        out.target.eye_order = EyeOrder::FirstIsRight;
        out.crop_x = 107;
        out.crop_y = 0;
        out.board_columns = 6;
        out.board_rows = 8;
        out.board_square_mm = 20.0;
        out.left = { 849.94, 849.84, 630.13, 421.76, 0., 0., 0., 0., 0. };
        out.right = { 851.74, 851.66, 624.75, 416.77, 0., 0., 0., 0., 0. };
        out.stereo.rotation[0] = 0.;
        out.stereo.rotation[1] = 0.;
        out.stereo.rotation[2] = 0.;
        out.stereo.translation_mm[0] = -79.47;
        out.stereo.translation_mm[1] = 0.;
        out.stereo.translation_mm[2] = 0.;
        out.rms_left_px = 0.418;
        out.rms_right_px = 0.424;
        out.rms_stereo_px = 0.421;
        out.pairs = 39;
        out.created_unix = 0;
        return true;
    }

    if (live.composite_width == 1280 && live.composite_height == 400 && live.eye_width == 640
        && live.eye_height == 400 && live.crop_width == 532 && live.crop_height == 400)
    {
        // Session A (ps4_measurements.md): 33 views, 1280x400@60, RMS 0.27 px.
        out.version = CalibrationProfile::format_version;
        out.camera_name = "PS4 Camera (built-in)";
        out.target = live;
        out.target.eye_order = EyeOrder::FirstIsRight;
        out.crop_x = 53;
        out.crop_y = 0;
        out.board_columns = 6;
        out.board_rows = 8;
        out.board_square_mm = 20.0;
        out.left = { 429.29, 429.60, 298.97, 208.27, 0., 0., 0., 0., 0. };
        out.right = { 428.96, 428.69, 308.17, 208.28, 0., 0., 0., 0., 0. };
        out.stereo.rotation[0] = 0.;
        out.stereo.rotation[1] = 0.;
        out.stereo.rotation[2] = 0.;
        out.stereo.translation_mm[0] = -79.57;
        out.stereo.translation_mm[1] = 0.;
        out.stereo.translation_mm[2] = 0.;
        out.rms_left_px = 0.254;
        out.rms_right_px = 0.268;
        out.rms_stereo_px = 0.270;
        out.pairs = 33;
        out.created_unix = 0;
        return true;
    }

    return false;
}

bool builtin_ps4_mono_intrinsics(int eye_width, int eye_height, EyeIntrinsics& out, std::string& description)
{
    out = {};
    description.clear();
    if (eye_width == 1280 && eye_height == 800)
    {
        // Session C (ps4_measurements.md): left lens at 1280x800.
        out = { 849.94, 849.84, 630.13, 421.76, 0., 0., 0., 0., 0. };
        description = "1280x800 PS4 lens, fx 849.9 px";
        return true;
    }
    if (eye_width == 640 && eye_height == 400)
    {
        // Session A (ps4_measurements.md): left lens at 640x400.
        out = { 429.29, 429.60, 298.97, 208.27, 0., 0., 0., 0., 0. };
        description = "640x400 PS4 lens, fx 429.3 px";
        return true;
    }
    return false;
}

} // namespace ps4_stereo
