#include "pose/pose_math.hpp"

#include <algorithm>
#include <cmath>

namespace ps4_stereo
{
namespace
{
constexpr float pi = 3.14159265358979323846f;

float clamp_acos(float v)
{
    return std::acos(std::clamp(v, -1.f, 1.f));
}
} // namespace

float vec_length(const Vec3& v)
{
    return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

float vec_dot(const Vec3& a, const Vec3& b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vec3 vec_normalized(const Vec3& v)
{
    const float len = vec_length(v);
    if (!(len > 1e-6f)) return {};
    return { v.x / len, v.y / len, v.z / len };
}

Quat quat_normalized(const Quat& q)
{
    const float len = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    if (!(len > 1e-8f)) return {};
    return { q.w / len, q.x / len, q.y / len, q.z / len };
}

Quat quat_conjugate(const Quat& q)
{
    return { q.w, -q.x, -q.y, -q.z };
}

Quat quat_multiply(const Quat& a, const Quat& b)
{
    return {
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    };
}

Quat quat_from_axis_angle(float angle_radians, const Vec3& axis)
{
    const Vec3 unit = vec_normalized(axis);
    const float half = 0.5f * angle_radians;
    const float s = std::sin(half);
    return quat_normalized({ std::cos(half), unit.x * s, unit.y * s, unit.z * s });
}

Quat quat_slerp(const Quat& from, const Quat& to, float t)
{
    t = std::clamp(t, 0.f, 1.f);
    Quat a = quat_normalized(from);
    Quat b = quat_normalized(to);

    float dot = a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
    if (dot < 0.f)
    {
        b = { -b.w, -b.x, -b.y, -b.z };
        dot = -dot;
    }

    if (dot > 0.9995f)
    {
        // Nearly identical: linear interpolation is accurate enough and avoids
        // dividing by a vanishing sine.
        return quat_normalized({ a.w + t * (b.w - a.w),
                                 a.x + t * (b.x - a.x),
                                 a.y + t * (b.y - a.y),
                                 a.z + t * (b.z - a.z) });
    }

    const float theta = clamp_acos(dot);
    const float sin_theta = std::sin(theta);
    const float wa = std::sin((1.f - t) * theta) / sin_theta;
    const float wb = std::sin(t * theta) / sin_theta;
    return quat_normalized({ wa * a.w + wb * b.w, wa * a.x + wb * b.x, wa * a.y + wb * b.y, wa * a.z + wb * b.z });
}

Vec3 quat_rotate(const Quat& q_in, const Vec3& v)
{
    const Quat q = quat_normalized(q_in);
    // v' = q * (0, v) * q^-1
    const Quat p{ 0.f, v.x, v.y, v.z };
    const Quat rotated = quat_multiply(quat_multiply(q, p), quat_conjugate(q));
    return { rotated.x, rotated.y, rotated.z };
}

Mat3 quat_to_matrix(const Quat& q_in)
{
    const Quat q = quat_normalized(q_in);
    const float w = q.w, x = q.x, y = q.y, z = q.z;

    Mat3 r;
    r.m[0][0] = 1.f - 2.f * (y * y + z * z);
    r.m[0][1] = 2.f * (x * y - w * z);
    r.m[0][2] = 2.f * (x * z + w * y);
    r.m[1][0] = 2.f * (x * y + w * z);
    r.m[1][1] = 1.f - 2.f * (x * x + z * z);
    r.m[1][2] = 2.f * (y * z - w * x);
    r.m[2][0] = 2.f * (x * z - w * y);
    r.m[2][1] = 2.f * (y * z + w * x);
    r.m[2][2] = 1.f - 2.f * (x * x + y * y);
    return r;
}

Quat image_to_network(const Quat& q)
{
    // Image space (X right, Y down, Z into the image) mapped onto network space
    // (X back, Y up, Z left): the axis components swap and flip accordingly.
    return { q.w, -q.z, -q.y, -q.x };
}

Intrinsics make_intrinsics(float diagonal_fov_deg, int width, int height)
{
    Intrinsics intrinsics;
    intrinsics.width = width;
    intrinsics.height = height;
    if (width <= 0 || height <= 0 || diagonal_fov_deg <= 0.f || diagonal_fov_deg >= 180.f)
        return intrinsics;

    const double diagonal = double(diagonal_fov_deg) * double(pi) / 180.;
    const double aspect_h = double(height) / double(width);
    const double aspect_w = double(width) / double(height);
    const double fov_w = 2. * std::atan(std::tan(diagonal / 2.) / std::sqrt(1. + aspect_h * aspect_h));
    const double fov_h = 2. * std::atan(std::tan(diagonal / 2.) / std::sqrt(1. + aspect_w * aspect_w));

    intrinsics.fov_w = float(fov_w);
    intrinsics.fov_h = float(fov_h);
    intrinsics.focal_w = float(1. / std::tan(0.5 * fov_w));
    intrinsics.focal_h = float(1. / std::tan(0.5 * fov_h));
    return intrinsics;
}

Intrinsics make_intrinsics_from_calibration(double fx, double fy, double cx, double cy, int crop_x, int crop_y,
                                            int width, int height)
{
    Intrinsics intrinsics;
    intrinsics.width = width;
    intrinsics.height = height;
    if (width <= 0 || height <= 0 || !(fx > 1.) || !(fy > 1.)) return intrinsics;

    intrinsics.focal_w = float(2. * fx / double(width));
    intrinsics.focal_h = float(2. * fy / double(height));
    intrinsics.fov_w = float(2. * std::atan(0.5 * double(width) / fx));
    intrinsics.fov_h = float(2. * std::atan(0.5 * double(height) / fy));
    intrinsics.principal_w = float((cx - double(crop_x)) / double(width));
    intrinsics.principal_h = float((cy - double(crop_y)) / double(height));
    return intrinsics;
}

void correct_lens_rotation(float rotation_x, float rotation_y, const Intrinsics& intrinsics, float& center_x,
                           float& center_y)
{
    correct_lens_rotation(rotation_x, rotation_y, 0.f, intrinsics, center_x, center_y);
}

void correct_lens_rotation(float rotation_x, float rotation_y, float rotation_z, const Intrinsics& intrinsics,
                           float& center_x, float& center_y)
{
    const float fx = intrinsics.pixel_focal_x();
    const float fy = intrinsics.pixel_focal_y();
    if (!(fx > 1.f) || !(fy > 1.f)) return;

    // Remove relative roll about the optical axis when present.
    if (std::fabs(rotation_z) > 1e-7f)
    {
        const float px = intrinsics.principal_x();
        const float py = intrinsics.principal_y();
        const float u = (center_x - px) / fx;
        const float v = (center_y - py) / fy;
        const float c = std::cos(-rotation_z);
        const float s = std::sin(-rotation_z);
        center_x = px + (u * c - v * s) * fx;
        center_y = py + (u * s + v * c) * fy;
    }

    // First-order pan/tilt shift aligns the right lens ray with the left lens.
    center_x -= fx * rotation_y;
    center_y += fy * rotation_x;
}

void undistort_point(const Intrinsics& intrinsics, float k1, float k2, float p1, float p2, float k3,
                     float& center_x, float& center_y)
{
    if (std::fabs(k1) < 1e-7f && std::fabs(k2) < 1e-7f && std::fabs(p1) < 1e-7f && std::fabs(p2) < 1e-7f
        && std::fabs(k3) < 1e-7f)
        return;

    const float fx = intrinsics.pixel_focal_x();
    const float fy = intrinsics.pixel_focal_y();
    if (!(fx > 1.f) || !(fy > 1.f)) return;

    const float px = intrinsics.principal_x();
    const float py = intrinsics.principal_y();
    const float xd = (center_x - px) / fx;
    const float yd = (center_y - py) / fy;

    // Fixed-point inversion of the Brown-Conrady distortion model. Three
    // iterations converge well below 0.01 px for the PS4 camera's mild lens
    // distortion.
    float x = xd;
    float y = yd;
    for (int iter = 0; iter < 4; ++iter)
    {
        const float r2 = x * x + y * y;
        const float radial = 1.f + r2 * (k1 + r2 * (k2 + r2 * k3));
        if (!(radial > 0.1f)) break;
        const float dx = 2.f * p1 * x * y + p2 * (r2 + 2.f * x * x);
        const float dy = p1 * (r2 + 2.f * y * y) + 2.f * p2 * x * y;
        x = (xd - dx) / radial;
        y = (yd - dy) / radial;
    }

    center_x = px + x * fx;
    center_y = py + y * fy;
}

bool project_to_pixel(const Vec3& camera_mm, const Intrinsics& intrinsics, float& pixel_x, float& pixel_y)
{
    if (!(camera_mm.z > 1e-3f)) return false;
    pixel_x = intrinsics.principal_x() + camera_mm.x / camera_mm.z * intrinsics.pixel_focal_x();
    pixel_y = intrinsics.principal_y() + camera_mm.y / camera_mm.z * intrinsics.pixel_focal_y();
    return true;
}

float monocular_depth_mm(float half_size_pixels, const Intrinsics& intrinsics)
{
    if (!(half_size_pixels > 1e-3f)) return 0.f;
    return intrinsics.pixel_focal_x() * head_reference_size_mm / (2.f * half_size_pixels);
}

bool depth_scale_from_samples(const DepthScaleSample* samples, int count, float& scale)
{
    scale = 0.f;
    if (!samples || count <= 0) return false;

    // Least squares through the origin: minimize sum((reported - scale *
    // measured)^2) gives scale = sum(measured * reported) / sum(measured^2).
    double numerator = 0.;
    double denominator = 0.;
    for (int i = 0; i < count; ++i)
    {
        const double measured = double(samples[i].measured_mm);
        const double reported = double(samples[i].reported_mm);
        if (!(measured > 1.) || !(reported > 1.)) return false;
        numerator += measured * reported;
        denominator += measured * measured;
    }
    if (!(denominator > 1e-6)) return false;

    scale = float(numerator / denominator);
    return scale > 0.f;
}

bool fov_for_depth_scale(float configured_fov_deg, float scale, float& corrected_fov_deg)
{
    corrected_fov_deg = 0.f;
    if (!(configured_fov_deg > 1.f && configured_fov_deg < 179.f)) return false;
    if (!(scale > 0.f)) return false;

    constexpr double deg_to_rad = 3.14159265358979323846 / 180.;
    constexpr double rad_to_deg = 180. / 3.14159265358979323846;

    // tan(fov' / 2) = half_diagonal / (focal / scale) = scale * tan(fov / 2).
    const double corrected = 2. * std::atan(double(scale) * std::tan(0.5 * double(configured_fov_deg) * deg_to_rad));
    const double degrees = corrected * rad_to_deg;
    if (!(degrees > 1. && degrees < 179.)) return false;

    corrected_fov_deg = float(degrees);
    return true;
}

namespace
{
// Rotate the head's forward axis onto the direction from the eye to the head, so
// that looking away from the optical axis still yields a sane orientation.
Quat rotation_correction(const Vec3& position_network)
{
    const Vec3 forward{ -1.f, 0.f, 0.f };
    const Vec3 target = vec_normalized(position_network);
    if (vec_length(target) < 1e-6f) return {};

    const Vec3 axis{ forward.y * target.z - forward.z * target.y,
                     forward.z * target.x - forward.x * target.z,
                     forward.x * target.y - forward.y * target.x };
    const float dot = vec_dot(forward, target);
    const float len = vec_length(axis);
    if (!(len > 1e-6f)) return {};
    return quat_from_axis_angle(std::atan2(len, dot), axis);
}

// Network space position from a camera space position.
Vec3 camera_to_network(const Vec3& camera_mm)
{
    return { -camera_mm.z, -camera_mm.y, -camera_mm.x };
}

Vec3 monocular_position_network(const EyeObservation& observation, const Intrinsics& intrinsics)
{
    const float depth = monocular_depth_mm(observation.half_size_pixels, intrinsics);
    const Vec3 camera{
        (observation.center_x - intrinsics.principal_x()) / intrinsics.pixel_focal_x() * depth,
        (observation.center_y - intrinsics.principal_y()) / intrinsics.pixel_focal_y() * depth,
        depth,
    };
    return camera_to_network(camera);
}

Quat eye_rotation_network(const EyeObservation& observation, const Intrinsics& intrinsics)
{
    const Quat correction = rotation_correction(monocular_position_network(observation, intrinsics));
    return quat_normalized(quat_multiply(correction, image_to_network(observation.rotation_image)));
}

float quat_angle_deg(const Quat& a, const Quat& b)
{
    // The dot product measures half the angle between two orientations.
    const float dot = std::fabs(a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z);
    return 2.f * clamp_acos(dot) * 180.f / pi;
}
} // namespace

namespace
{
// The disparity counts in full while it agrees with the size based depth to
// within kAgreementTrusted and not at all past kAgreementRejected, ramping
// linearly between the two so a frame crossing the band does not step the depth.
constexpr float kAgreementTrusted = 0.15f;
constexpr float kAgreementRejected = 0.6f;
// Disparity depths outside this range are not a head in front of this camera.
constexpr float kStereoMinDepthMm = 150.f;
constexpr float kStereoMaxDepthMm = 3000.f;
// Two views of one rigid head must agree on its orientation. Below the start
// angle both eyes blend normally; across [start, end] the non-preferred eye's
// weight ramps smoothly to zero so pitch-up foreshortening never causes a
// binary snap; past the end angle the worse eye is dropped altogether.
constexpr float kRotationRampStartDeg = 8.f;
constexpr float kRotationRampEndDeg = 15.f;
// How much better the other eye has to score before it takes the choice over.
constexpr float kPreferenceMargin = 0.1f;
} // namespace

int choose_single_eye(float left_score, float right_score, float margin, StereoFusionState& state)
{
    const bool right_better = right_score > left_score;
    const int better = right_better ? 1 : 0;
    const float better_score = right_better ? right_score : left_score;
    const float kept_score = state.preferred_eye == 1 ? right_score : left_score;

    if (state.preferred_eye >= 0 && kept_score >= better_score - std::max(margin, 0.f)) return state.preferred_eye;

    state.preferred_eye = better;
    return better;
}

bool EyeSwapWatch::update(bool swapped)
{
    if (fired_) return false;
    if (!swapped)
    {
        consecutive_ = 0;
        return false;
    }

    if (++consecutive_ < eye_swap_confirm_frames) return false;

    fired_ = true;
    return true;
}

void EyeSwapWatch::reset()
{
    consecutive_ = 0;
    fired_ = false;
}

bool stereo_centre_residual_px(const EyeObservation& left,
                               const Intrinsics& left_intrinsics,
                               const EyeObservation& right,
                               const Intrinsics& right_intrinsics,
                               float depth_mm,
                               float baseline_mm,
                               float& residual_px)
{
    residual_px = 0.f;
    if (!(depth_mm > 1.f) || !(baseline_mm > 0.f)) return false;

    const float focal_left_x = left_intrinsics.pixel_focal_x();
    const float focal_left_y = left_intrinsics.pixel_focal_y();
    const float focal_right_x = right_intrinsics.pixel_focal_x();
    const float focal_right_y = right_intrinsics.pixel_focal_y();
    if (!(focal_left_x > 0.f) || !(focal_left_y > 0.f) || !(focal_right_x > 0.f) || !(focal_right_y > 0.f)) return false;

    // Left view to camera space, then into the right view, whose centre sits
    // baseline_mm to the right.
    const float x = (left.center_x - left_intrinsics.principal_x()) / focal_left_x * depth_mm;
    const float y = (left.center_y - left_intrinsics.principal_y()) / focal_left_y * depth_mm;
    const float right_x = (x - baseline_mm) / depth_mm * focal_right_x + right_intrinsics.principal_x();
    const float right_y = y / depth_mm * focal_right_y + right_intrinsics.principal_y();

    // And the other way round, so a bad detection on one eye is not charged to
    // the other.
    const float right_camera_x = (right.center_x - right_intrinsics.principal_x()) / focal_right_x * depth_mm;
    const float right_camera_y = (right.center_y - right_intrinsics.principal_y()) / focal_right_y * depth_mm;
    const float left_x = (right_camera_x + baseline_mm) / depth_mm * focal_left_x + left_intrinsics.principal_x();
    const float left_y = right_camera_y / depth_mm * focal_left_y + left_intrinsics.principal_y();

    const float to_right_x = right.center_x - right_x;
    const float to_right_y = right.center_y - right_y;
    const float to_left_x = left.center_x - left_x;
    const float to_left_y = left.center_y - left_y;
    residual_px = 0.5f * (std::sqrt(to_right_x * to_right_x + to_right_y * to_right_y)
                         + std::sqrt(to_left_x * to_left_x + to_left_y * to_left_y));
    return true;
}

bool predict_other_eye_search_roi(const EyeObservation& source,
                                  const Intrinsics& source_intrinsics,
                                  const Intrinsics& target_intrinsics,
                                  float baseline_mm,
                                  bool source_is_left,
                                  BoundingBoxF& search_roi)
{
    search_roi = {};
    if (!source.valid || !(baseline_mm > 1.f)) return false;
    if (source_intrinsics.width <= 0 || source_intrinsics.height <= 0 || target_intrinsics.width <= 0
        || target_intrinsics.height <= 0)
        return false;

    const float fx_src = source_intrinsics.pixel_focal_x();
    const float fy_src = source_intrinsics.pixel_focal_y();
    if (!(fx_src > 1.f) || !(fy_src > 1.f)) return false;

    const float raw_depth = monocular_depth_mm(source.half_size_pixels, source_intrinsics);
    if (!(raw_depth > 1.f)) return false;
    const float depth = std::clamp(raw_depth, kStereoMinDepthMm, kStereoMaxDepthMm);

    const float x_src = (source.center_x - source_intrinsics.principal_x()) / fx_src * depth;
    const float y_src = (source.center_y - source_intrinsics.principal_y()) / fy_src * depth;
    const float x_tgt = source_is_left ? (x_src - baseline_mm) : (x_src + baseline_mm);

    float pred_x = 0.f, pred_y = 0.f;
    if (!project_to_pixel({ x_tgt, y_src, depth }, target_intrinsics, pred_x, pred_y)) return false;

    const float tw = float(target_intrinsics.width);
    const float th = float(target_intrinsics.height);
    if (pred_x < -0.25f * tw || pred_x > 1.25f * tw || pred_y < -0.25f * th || pred_y > 1.25f * th) return false;

    // ~2x zoom 4:3 search window around the epipolar prediction: wide enough
    // for head-and-shoulders localizer context while doubling face resolution.
    const float head_extent = !source.box.empty()
        ? std::max(source.box.width, source.box.height)
        : (2.f * source.half_size_pixels);
    const float roi_w = std::clamp(std::max(head_extent * 2.8f, tw * 0.45f), tw * 0.35f, tw * 0.65f);
    const float roi_h = std::min(th, roi_w * 0.75f);

    const float rx = std::clamp(pred_x - 0.5f * roi_w, 0.f, std::max(0.f, tw - roi_w));
    const float ry = std::clamp(pred_y - 0.5f * roi_h, 0.f, std::max(0.f, th - roi_h));
    search_roi = { rx, ry, roi_w, roi_h };
    return !search_roi.empty();
}

bool fuse_eyes(const EyeObservation& left,
               const EyeObservation& right,
               const Intrinsics& left_intrinsics,
               const Intrinsics& right_intrinsics,
               float baseline_mm,
               float stereo_weight,
               StereoFusionState& state,
               FusedPose& pose,
               FusionDiagnostics& diagnostics)
{
    pose = {};
    diagnostics = {};

    bool has_left = left.valid;
    bool has_right = right.valid;
    if (!has_left && !has_right) return false;

    // Do not pair a frozen held observation with a live eye: moving the head
    // while one eye is frozen injects false stereo disparity and rotation lag.
    if (has_left && has_right && left.held != right.held)
    {
        if (left.held)
            has_left = false;
        else
            has_right = false;
    }

    // An eye that was being kept and is gone this frame has forfeited the choice,
    // so the next disagreement is decided from the scores again.
    if ((state.preferred_eye == 0 && !has_left) || (state.preferred_eye == 1 && !has_right)) state.preferred_eye = -1;

    const Quat rot_left = has_left ? eye_rotation_network(left, left_intrinsics) : Quat{};
    const Quat rot_right = has_right ? eye_rotation_network(right, right_intrinsics) : Quat{};

    // Two views of one rigid head have to agree on its orientation. Taking the
    // smaller of the post-correction delta (which removes physical stereo
    // convergence at close range) and the raw image-space delta prevents false
    // single-eye fallbacks when sitting close (~400-450 mm). Across
    // [kRotationRampStartDeg, kRotationRampEndDeg] the non-preferred eye fades
    // out smoothly instead of snapping at a hard threshold.
    const bool have_rot_unc =
        has_left && has_right && left.rot_uncertainty_deg > 1e-4f && right.rot_uncertainty_deg > 1e-4f;
    auto pick_preferred_eye = [&]() -> int {
        if (have_rot_unc)
        {
            // Prefer the lower-uncertainty eye immediately (instead of waiting
            // for the periodic localizer score refresh), with a proportional
            // 10% hysteresis margin so close estimates never chatter.
            const float eff_l = (left.score > 0.f ? left.score : 1.f) / std::max(0.5f, left.rot_uncertainty_deg);
            const float eff_r = (right.score > 0.f ? right.score : 1.f) / std::max(0.5f, right.rot_uncertainty_deg);
            return choose_single_eye(eff_l, eff_r, kPreferenceMargin * std::max(eff_l, eff_r), state);
        }
        return choose_single_eye(left.score, right.score, kPreferenceMargin, state);
    };

    float left_rot_fade = 1.f;
    float right_rot_fade = 1.f;
    if (has_left && has_right)
    {
        const float raw_delta =
            quat_angle_deg(image_to_network(left.rotation_image), image_to_network(right.rotation_image));
        const float corrected_delta = quat_angle_deg(rot_left, rot_right);
        diagnostics.rotation_delta_deg = std::min(raw_delta, corrected_delta);
        if (diagnostics.rotation_delta_deg >= kRotationRampEndDeg)
        {
            if (pick_preferred_eye() == 1)
                has_left = false;
            else
                has_right = false;
        }
        else if (diagnostics.rotation_delta_deg > kRotationRampStartDeg)
        {
            const float fade = 1.f
                - (diagnostics.rotation_delta_deg - kRotationRampStartDeg)
                      / (kRotationRampEndDeg - kRotationRampStartDeg);
            if (pick_preferred_eye() == 1)
                left_rot_fade = fade;
            else
                right_rot_fade = fade;
        }
    }

    // Per-eye base trust from localizer score and box visibility.
    const float base_left = has_left
        ? std::max(0.05f, (left.score > 0.f ? left.score : 1.f) * std::clamp(left.visibility, 0.1f, 1.f))
        : 0.f;
    const float base_right = has_right
        ? std::max(0.05f, (right.score > 0.f ? right.score : 1.f) * std::clamp(right.visibility, 0.1f, 1.f))
        : 0.f;

    // Precision-weighted rotation trust (inverse variance 1 / (sigma^2 + floor))
    // when the pose model exposes per-frame rotaxis_scales_tril.
    const bool use_rot_unc =
        has_left && has_right && left.rot_uncertainty_deg > 1e-4f && right.rot_uncertainty_deg > 1e-4f;
    constexpr float kRotVarFloor = 0.25f; // (0.5 deg)^2 floor
    const float q_rot_left = base_left * left_rot_fade
        * (use_rot_unc ? 1.f / (left.rot_uncertainty_deg * left.rot_uncertainty_deg + kRotVarFloor) : 1.f);
    const float q_rot_right = base_right * right_rot_fade
        * (use_rot_unc ? 1.f / (right.rot_uncertainty_deg * right.rot_uncertainty_deg + kRotVarFloor) : 1.f);
    const float q_rot_sum = q_rot_left + q_rot_right;
    const float target_w_rot_right = q_rot_sum > 0.f ? q_rot_right / q_rot_sum : 0.f;

    // Precision-weighted position & head-size trust from pos_size_scales_tril.
    const bool use_pos_unc =
        has_left && has_right && left.pos_uncertainty_px > 1e-4f && right.pos_uncertainty_px > 1e-4f;
    const bool use_size_unc =
        has_left && has_right && left.size_uncertainty_px > 1e-4f && right.size_uncertainty_px > 1e-4f;
    constexpr float kPxVarFloor = 1.f; // (1 px)^2 floor

    const float q_pos_left =
        base_left * (use_pos_unc ? 1.f / (left.pos_uncertainty_px * left.pos_uncertainty_px + kPxVarFloor) : 1.f);
    const float q_pos_right =
        base_right * (use_pos_unc ? 1.f / (right.pos_uncertainty_px * right.pos_uncertainty_px + kPxVarFloor) : 1.f);
    const float q_pos_sum = q_pos_left + q_pos_right;
    const float target_w_pos_right = q_pos_sum > 0.f ? q_pos_right / q_pos_sum : 0.f;

    const float q_size_left = use_size_unc
        ? base_left / (left.size_uncertainty_px * left.size_uncertainty_px + kPxVarFloor)
        : q_pos_left;
    const float q_size_right = use_size_unc
        ? base_right / (right.size_uncertainty_px * right.size_uncertainty_px + kPxVarFloor)
        : q_pos_right;
    const float q_size_sum = q_size_left + q_size_right;
    const float target_w_size_right = q_size_sum > 0.f ? q_size_right / q_size_sum : 0.f;

    // Temporally smooth the left/right blend weights across frames so noisy
    // per-frame uncertainty cannot bounce yaw between the two lenses at rest,
    // and an eye returning after a brief dropout eases back in without popping.
    float w_rot_right = target_w_rot_right;
    float w_pos_right = target_w_pos_right;
    float w_size_right = target_w_size_right;
    if (has_left && has_right)
    {
        if (!state.weights_initialized)
        {
            state.smooth_w_rot_right = target_w_rot_right;
            state.smooth_w_pos_right = target_w_pos_right;
            state.smooth_w_size_right = target_w_size_right;
            state.weights_initialized = true;
        }
        else
        {
            const float rot_alpha = diagnostics.rotation_delta_deg > kRotationRampStartDeg ? 0.35f : 0.12f;
            constexpr float pos_alpha = 0.12f;
            state.smooth_w_rot_right += rot_alpha * (target_w_rot_right - state.smooth_w_rot_right);
            state.smooth_w_pos_right += pos_alpha * (target_w_pos_right - state.smooth_w_pos_right);
            state.smooth_w_size_right += pos_alpha * (target_w_size_right - state.smooth_w_size_right);
        }
        w_rot_right = std::clamp(state.smooth_w_rot_right, 0.f, 1.f);
        w_pos_right = std::clamp(state.smooth_w_pos_right, 0.f, 1.f);
        w_size_right = std::clamp(state.smooth_w_size_right, 0.f, 1.f);
    }
    else
    {
        const float single_right = has_right ? 1.f : 0.f;
        state.smooth_w_rot_right = single_right;
        state.smooth_w_pos_right = single_right;
        state.smooth_w_size_right = single_right;
        state.weights_initialized = true;
        w_rot_right = single_right;
        w_pos_right = single_right;
        w_size_right = single_right;
    }
    const float w_pos_left = 1.f - w_pos_right;
    const float w_size_left = 1.f - w_size_right;

    diagnostics.uncertainty_used = use_rot_unc || use_pos_unc || use_size_unc;
    if (use_rot_unc)
    {
        const float inv_var = 1.f / (left.rot_uncertainty_deg * left.rot_uncertainty_deg)
            + 1.f / (right.rot_uncertainty_deg * right.rot_uncertainty_deg);
        diagnostics.rot_uncertainty_deg = inv_var > 0.f ? 1.f / std::sqrt(inv_var) : 0.f;
    }
    else if (has_left && left.rot_uncertainty_deg > 0.f)
        diagnostics.rot_uncertainty_deg = left.rot_uncertainty_deg;
    else if (has_right && right.rot_uncertainty_deg > 0.f)
        diagnostics.rot_uncertainty_deg = right.rot_uncertainty_deg;

    const float depth_left = has_left ? monocular_depth_mm(left.half_size_pixels, left_intrinsics) : 0.f;
    const float depth_right = has_right ? monocular_depth_mm(right.half_size_pixels, right_intrinsics) : 0.f;
    diagnostics.depth_left_mm = depth_left;
    diagnostics.depth_right_mm = depth_right;

    const float depth_mono = (has_left && has_right) ? (w_size_left * depth_left + w_size_right * depth_right)
                                                     : (has_left ? depth_left : depth_right);
    if (!(depth_mono > 1.f)) return false;

    if (has_left && has_right)
    {
        float residual = 0.f;
        if (stereo_centre_residual_px(left, left_intrinsics, right, right_intrinsics, depth_mono, baseline_mm,
                                      residual))
            diagnostics.stereo_residual_px = residual;
    }

    // Stereo disparity: for a rectified pair the head center shifts left in the
    // right eye by focal * baseline / depth.
    float depth_stereo = 0.f;
    float disparity = 0.f;
    float ramp = 0.f;
    if (has_left && has_right && baseline_mm > 1.f)
    {
        // A disparity is a shift between the two images, so it is measured from
        // each eye's own principal point. A calibration puts them a few pixels
        // apart, and the raw difference between the centres would carry that
        // offset straight into the depth.
        disparity = (left.center_x - left_intrinsics.principal_x())
            - (right.center_x - right_intrinsics.principal_x());
        diagnostics.disparity_px = disparity;
        diagnostics.eye_order_suspect = disparity < -1.f;

        if (disparity > 0.5f)
        {
            const float focal = 0.5f * (left_intrinsics.pixel_focal_x() + right_intrinsics.pixel_focal_x());
            depth_stereo = focal * baseline_mm / disparity;
            diagnostics.depth_stereo_mm = depth_stereo;
            if (depth_stereo > kStereoMinDepthMm && depth_stereo < kStereoMaxDepthMm)
            {
                // A small baseline makes far-away disparity noisy and a mismatch
                // usually means a bad detection, so the disparity only counts as
                // far as it agrees with the size based depth. The weight ramps
                // down instead of switching off, so a frame that crosses the
                // threshold does not step the depth.
                const float relative_error = std::fabs(depth_stereo - depth_mono) / depth_mono;
                ramp = 1.f - std::clamp((relative_error - kAgreementTrusted) / (kAgreementRejected - kAgreementTrusted),
                                        0.f, 1.f);

                // Also attenuate stereo disparity weight when model center
                // uncertainty is large relative to the measured disparity.
                if (use_pos_unc)
                {
                    const float disp_sigma = std::sqrt(left.pos_uncertainty_px * left.pos_uncertainty_px
                                                       + right.pos_uncertainty_px * right.pos_uncertainty_px);
                    const float rel_sigma = disp_sigma / disparity;
                    const float disp_trust = 1.f - std::clamp((rel_sigma - 0.15f) / (0.50f - 0.15f), 0.f, 1.f);
                    ramp *= disp_trust;
                }
            }
        }
    }

    const float weight = ramp * std::clamp(stereo_weight, 0.f, 1.f);
    const float depth = weight * depth_stereo + (1.f - weight) * depth_mono;
    diagnostics.depth_fused_mm = depth;
    if (!(depth > 1.f)) return false;

    float x = 0.f;
    float y = 0.f;
    if (has_left)
    {
        x += w_pos_left * ((left.center_x - left_intrinsics.principal_x()) / left_intrinsics.pixel_focal_x() * depth);
        y += w_pos_left * ((left.center_y - left_intrinsics.principal_y()) / left_intrinsics.pixel_focal_y() * depth);
    }
    if (has_right)
    {
        // The right eye sits baseline_mm to the right of the left one.
        x += w_pos_right * ((right.center_x - right_intrinsics.principal_x()) / right_intrinsics.pixel_focal_x() * depth
                            + baseline_mm);
        y += w_pos_right * ((right.center_y - right_intrinsics.principal_y()) / right_intrinsics.pixel_focal_y() * depth);
    }

    pose.position_camera_mm = { x, y, depth };

    // Precision-weighted blend of both eyes averages out independent noise
    // while favoring the lower-uncertainty, better-visible view.
    if (has_left && has_right)
        pose.rotation = quat_slerp(rot_left, rot_right, w_rot_right);
    else if (has_left)
        pose.rotation = rot_left;
    else
        pose.rotation = rot_right;

    diagnostics.stereo_used = weight > 0.f;
    return true;
}

void PoseFilter::reset()
{
    started_ = false;
    stage1_ = {};
    state_ = {};
    slow_started_ = false;
    slow_ = {};
    smoothed_alpha_linear_ = 0.f;
    smoothed_alpha_angular_ = 0.f;
    baseline_rot_unc_ = 0.f;
}

FusedPose PoseFilter::update(const FusedPose& input, float dt_s, const PoseFilterSettings& settings)
{
    // Speeds below these are stillness. A hand held head still wobbles by a few
    // tenths of a millimetre per frame, which is tens of millimetres a second.
    constexpr float still_speed_mm = 25.f;
    constexpr float still_speed_deg = 16.f;

    const float smoothing = std::clamp(settings.smoothing, 0.f, 0.95f);
    if (!started_ || !(dt_s > 1e-5f))
    {
        stage1_ = input;
        state_ = input;
        started_ = true;
        slow_ = input;
        slow_started_ = true;
        smoothed_alpha_linear_ = 0.f;
        smoothed_alpha_angular_ = 0.f;
        baseline_rot_unc_ = settings.measurement_rot_uncertainty_deg > 1e-4f
            ? settings.measurement_rot_uncertainty_deg
            : 0.f;
        return input;
    }

    // A frame that took far too long (a stalled grab) would otherwise get a
    // coefficient of one and let the whole measurement through, and a burst of
    // very short frames would over smooth. Both are bounded here.
    const float dt = std::clamp(dt_s, 1.f / 240.f, 1.f / 20.f);

    if (smoothing <= 0.001f)
    {
        // Turning smoothing off makes the filter coefficient one, but the
        // physical step limits still protect the output from a one-frame model
        // glitch. Without this path, zero smoothing bypassed those limits too.
        const Vec3 delta{ input.position_camera_mm.x - state_.position_camera_mm.x,
                          input.position_camera_mm.y - state_.position_camera_mm.y,
                          input.position_camera_mm.z - state_.position_camera_mm.z };
        Vec3 step = delta;
        const float max_linear_step = std::max(settings.max_linear_speed_mm_s, 0.f) * dt;
        const float step_length = vec_length(step);
        if (max_linear_step > 0.f && step_length > max_linear_step)
        {
            const float scale = max_linear_step / step_length;
            step = { step.x * scale, step.y * scale, step.z * scale };
        }

        const float max_angle_step = std::max(settings.max_angular_speed_deg_s, 0.f) * dt;
        const float measurement_angle = quat_angle_deg(state_.rotation, input.rotation);
        const float rotation_fraction = max_angle_step > 0.f && measurement_angle > max_angle_step
            ? max_angle_step / measurement_angle
            : 1.f;
        state_.rotation = quat_slerp(state_.rotation, input.rotation, rotation_fraction);
        state_.position_camera_mm = { state_.position_camera_mm.x + step.x,
                                      state_.position_camera_mm.y + step.y,
                                      state_.position_camera_mm.z + step.z };
        stage1_ = state_;
        slow_ = input;
        slow_started_ = true;
        return state_;
    }

    // Two-pole critically-damped low pass: scale rest cutoff by ~1.35x so the
    // smoothing slider keeps the same rest responsiveness while eliminating
    // first-order velocity discontinuities (micro-steps during yaw turns).
    const float cutoff_rest = -std::log(smoothing) * 60.f / (2.f * pi) * 1.35f;

    const Vec3 delta{ input.position_camera_mm.x - stage1_.position_camera_mm.x,
                      input.position_camera_mm.y - stage1_.position_camera_mm.y,
                      input.position_camera_mm.z - stage1_.position_camera_mm.z };

    if (!slow_started_)
    {
        slow_ = state_;
        slow_started_ = true;
    }
    const float slow_step = std::clamp(6.f * dt, 0.02f, 0.5f);
    const Vec3 slow_delta{ input.position_camera_mm.x - slow_.position_camera_mm.x,
                           input.position_camera_mm.y - slow_.position_camera_mm.y,
                           input.position_camera_mm.z - slow_.position_camera_mm.z };
    const float slow_angle_deg = quat_angle_deg(slow_.rotation, input.rotation);
    const float speed_scale = slow_step / (dt * (1.f - slow_step));
    const float linear_speed = std::max(vec_length(slow_delta) * speed_scale - still_speed_mm, 0.f);
    const float angular_speed = std::max(slow_angle_deg * speed_scale - still_speed_deg, 0.f);

    const float linear_cutoff = cutoff_rest + std::max(settings.beta_linear, 0.f) * linear_speed;
    const float angular_cutoff = cutoff_rest + std::max(settings.beta_angular, 0.f) * angular_speed;
    const float target_alpha_linear = std::clamp(1.f - std::exp(-2.f * pi * linear_cutoff * dt), 0.f, 1.f);
    const float target_alpha_angular = std::clamp(1.f - std::exp(-2.f * pi * angular_cutoff * dt), 0.f, 1.f);

    // Smooth the filter coefficients themselves so crossing the stillness
    // threshold opens the filter smoothly instead of snapping during turns.
    const float alpha_slew = std::clamp(10.f * dt, 0.05f, 0.5f);
    smoothed_alpha_linear_ = smoothed_alpha_linear_ > 0.f
        ? smoothed_alpha_linear_ + alpha_slew * (target_alpha_linear - smoothed_alpha_linear_)
        : target_alpha_linear;
    smoothed_alpha_angular_ = smoothed_alpha_angular_ > 0.f
        ? smoothed_alpha_angular_ + alpha_slew * (target_alpha_angular - smoothed_alpha_angular_)
        : target_alpha_angular;

    // Physical speed limits on the incoming step.
    const float max_linear_step = std::max(settings.max_linear_speed_mm_s, 0.f) * dt;
    const float max_angle_step = std::max(settings.max_angular_speed_deg_s, 0.f) * dt;

    Vec3 step = delta;
    const float step_length = vec_length(step);
    if (max_linear_step > 0.f && step_length > max_linear_step)
    {
        const float scale = max_linear_step / step_length;
        step = { step.x * scale, step.y * scale, step.z * scale };
    }

    Quat target_rotation = input.rotation;
    const float measurement_angle = quat_angle_deg(stage1_.rotation, input.rotation);
    if (max_angle_step > 0.f && measurement_angle > max_angle_step)
        target_rotation = quat_slerp(stage1_.rotation, input.rotation, max_angle_step / measurement_angle);

    // Built-in micro-deadband (0.04 deg / 0.15 mm) attenuates sub-pixel noise at
    // rest so external filters like Accela can be turned off.
    float alpha_lin = step_length < 0.15f ? smoothed_alpha_linear_ * (step_length / 0.15f)
                                          : smoothed_alpha_linear_;
    float alpha_ang = measurement_angle < 0.04f ? smoothed_alpha_angular_ * (measurement_angle / 0.04f)
                                                : smoothed_alpha_angular_;

    // Uncertainty-aware spike damping: frames whose model angular uncertainty
    // spikes well above the slow running baseline (> 1.25x) attenuate Pole 1
    // trust smoothly so blurry/profile frames cannot jerk the pose, while crisp
    // frames run at full speed with zero added lag.
    if (settings.measurement_rot_uncertainty_deg > 1e-4f)
    {
        const float meas_unc = settings.measurement_rot_uncertainty_deg;
        if (!(baseline_rot_unc_ > 1e-4f))
        {
            baseline_rot_unc_ = meas_unc;
        }
        else
        {
            const float ratio = meas_unc / std::max(0.5f, baseline_rot_unc_);
            if (ratio > 1.25f)
            {
                const float inv = 1.25f / ratio;
                const float trust_ang = std::clamp(inv * inv, 0.20f, 1.0f);
                const float trust_lin = std::clamp(inv, 0.35f, 1.0f);
                alpha_ang *= trust_ang;
                alpha_lin *= trust_lin;
            }
            const float clamped_for_base = std::min(meas_unc, 2.5f * baseline_rot_unc_);
            const float base_alpha = std::clamp(0.5f * dt, 0.002f, 0.05f);
            baseline_rot_unc_ += base_alpha * (clamped_for_base - baseline_rot_unc_);
        }
    }

    // Pole 1
    stage1_.rotation = quat_slerp(stage1_.rotation, target_rotation, alpha_ang);
    stage1_.position_camera_mm = { stage1_.position_camera_mm.x + alpha_lin * step.x,
                                   stage1_.position_camera_mm.y + alpha_lin * step.y,
                                   stage1_.position_camera_mm.z + alpha_lin * step.z };

    // Pole 2 (C1 velocity continuity)
    state_.rotation = quat_slerp(state_.rotation, stage1_.rotation, smoothed_alpha_angular_);
    state_.position_camera_mm = {
        state_.position_camera_mm.x + smoothed_alpha_linear_ * (stage1_.position_camera_mm.x - state_.position_camera_mm.x),
        state_.position_camera_mm.y + smoothed_alpha_linear_ * (stage1_.position_camera_mm.y - state_.position_camera_mm.y),
        state_.position_camera_mm.z + smoothed_alpha_linear_ * (stage1_.position_camera_mm.z - state_.position_camera_mm.z),
    };

    slow_.position_camera_mm = { slow_.position_camera_mm.x + slow_step * slow_delta.x,
                                 slow_.position_camera_mm.y + slow_step * slow_delta.y,
                                 slow_.position_camera_mm.z + slow_step * slow_delta.z };
    slow_.rotation = quat_slerp(slow_.rotation, input.rotation, slow_step);
    return state_;
}

Vec3 neck_position_network(const FusedPose& pose, const Vec3& neck_offset_mm)
{
    const Vec3 position_network = camera_to_network(pose.position_camera_mm);
    const Vec3 offset = quat_rotate(pose.rotation, neck_offset_mm);
    return { position_network.x + offset.x,
             position_network.y + offset.y,
             position_network.z + offset.z };
}

CenterReference make_center_reference(const FusedPose& pose, const Vec3& neck_offset_mm)
{
    CenterReference reference;
    reference.valid = true;
    reference.rotation = quat_normalized(pose.rotation);
    reference.position_network = neck_position_network(pose, neck_offset_mm);
    return reference;
}

PoseEuler to_opentrack_pose(const FusedPose& pose, const Vec3& neck_offset_mm, const CenterReference& center)
{
    Vec3 position = neck_position_network(pose, neck_offset_mm);
    Quat rotation = pose.rotation;

    if (center.valid)
    {
        position = { position.x - center.position_network.x,
                     position.y - center.position_network.y,
                     position.z - center.position_network.z };
        // Relative orientation, so the reference pose is exactly zero rotation.
        rotation = quat_multiply(quat_conjugate(center.rotation), rotation);
    }

    const Mat3 r = quat_to_matrix(rotation);
    // Same decomposition tracker-neuralnet uses: the head's forward axis is the
    // first matrix column, which makes yaw and pitch independent of roll.
    const float yaw = std::atan2(r.m[2][0], r.m[0][0]);
    const float pitch = std::atan2(r.m[1][0], std::sqrt(r.m[2][0] * r.m[2][0] + r.m[0][0] * r.m[0][0]));
    const float roll = std::atan2(r.m[1][2], r.m[1][1]);

    constexpr double rad_to_deg = 180. / 3.14159265358979323846;

    PoseEuler out;
    out.yaw_deg = rad_to_deg * double(yaw);
    out.pitch_deg = rad_to_deg * double(pitch);
    out.roll_deg = -rad_to_deg * double(roll);
    // Millimetres to centimetres, with the axis mapping OpenTrack expects.
    out.tx_cm = -double(position.z) * 0.1;
    out.ty_cm = double(position.y) * 0.1;
    out.tz_cm = -double(position.x) * 0.1;
    return out;
}

bool baseline_for_depth(float measured_depth_mm, float disparity_px, float diagonal_fov_deg,
                        int image_width, int image_height, float& baseline_mm)
{
    baseline_mm = 0.f;
    if (!(measured_depth_mm > 1.f) || !(disparity_px > 0.5f)) return false;

    // Same focal length fuse_eyes() uses: the disparity is measured in pixels of
    // one eye's image, so the image size belongs in the conversion.
    const Intrinsics intrinsics = make_intrinsics(diagonal_fov_deg, image_width, image_height);
    const float focal = intrinsics.pixel_focal_x();
    if (!(focal > 1.f)) return false;

    baseline_mm = measured_depth_mm * disparity_px / focal;
    return baseline_mm > 0.1f;
}

bool filter_noise_gain(float smoothing, float dt_s, float& gain)
{
    gain = 1.f;
    if (!(dt_s > 1e-4f)) return false;

    const float setting = std::clamp(smoothing, 0.f, 0.95f);
    if (setting <= 0.001f) return true;

    const float dt = std::clamp(dt_s, 1.f / 240.f, 1.f / 20.f);
    const float cutoff = -std::log(setting) * 60.f / (2.f * pi);
    const float alpha = std::clamp(1.f - std::exp(-2.f * pi * cutoff * dt), 0.f, 1.f);
    if (!(alpha < 1.f)) return true;

    // A one pole filter turns white noise of variance v into variance
    // alpha v / (2 - alpha).
    gain = std::sqrt(alpha / (2.f - alpha));
    return true;
}

bool smoothing_for_jitter(float measured_std_mm, float current_smoothing, float target_std_mm,
                          float dt_s, float& smoothing)
{
    smoothing = std::clamp(current_smoothing, 0.f, 0.95f);
    if (!(measured_std_mm > 0.f) || !(target_std_mm > 0.f)) return false;

    // The jitter that was measured is what the filter left of the measurement's
    // own jitter, so divide that back out before choosing a new setting.
    float current_gain = 1.f;
    if (!filter_noise_gain(current_smoothing, dt_s, current_gain) || !(current_gain > 1e-3f)) return false;
    const float input_std = measured_std_mm / current_gain;

    float gain = 1.f;
    if (!filter_noise_gain(0.f, dt_s, gain)) return false;
    if (input_std * gain <= target_std_mm)
    {
        smoothing = 0.f;
        return true;
    }

    // The gain falls as the setting rises, so bisect for the lightest setting
    // that reaches the target.
    float low = 0.f;
    float high = 0.95f;
    for (int i = 0; i < 40; ++i)
    {
        const float mid = 0.5f * (low + high);
        if (!filter_noise_gain(mid, dt_s, gain)) return false;
        if (input_std * gain > target_std_mm)
            low = mid;
        else
            high = mid;
    }

    smoothing = high;
    return true;
}

} // namespace ps4_stereo
