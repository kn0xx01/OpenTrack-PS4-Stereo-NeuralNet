#pragma once

// Quaternion/vector helpers plus the geometry that turns the two eyes' head
// observations into a single six degree of freedom pose.
//
// Coordinate systems:
//  * "camera" space follows the pinhole convention: X right, Y down, Z forward
//    into the scene, in millimetres.
//  * "network" space is the frame tracker-neuralnet publishes from:
//    X points away from the user (so depth is -X), Y up, and Z the lateral axis
//    the neural net tracker's controls label "Right".
//
// Rotation quaternions are stored as (w, x, y, z) and are unit length.

namespace ps4_stereo
{

struct Vec3
{
    float x = 0.f, y = 0.f, z = 0.f;
};

struct Quat
{
    float w = 1.f, x = 0.f, y = 0.f, z = 0.f;
};

struct Mat3
{
    // Row major, m[row][column].
    float m[3][3] = {};
};

// Approximate height of a human head in millimetres. The pose network reports
// the head size as seen by the camera; it is compared against this value to
// recover distance for a single view.
constexpr float head_reference_size_mm = 200.f;

Quat quat_normalized(const Quat& q);
Quat quat_multiply(const Quat& a, const Quat& b);
Quat quat_conjugate(const Quat& q);
Quat quat_from_axis_angle(float angle_radians, const Vec3& axis);
Quat quat_slerp(const Quat& from, const Quat& to, float t);
Vec3 quat_rotate(const Quat& q, const Vec3& v);
Mat3 quat_to_matrix(const Quat& q);

// The pose models emit rotations in image space (X right, Y down, Z into the
// image). This converts them into network space.
Quat image_to_network(const Quat& q);

float vec_length(const Vec3& v);
Vec3 vec_normalized(const Vec3& v);
float vec_dot(const Vec3& a, const Vec3& b);

// Pinhole intrinsics of one eye, derived from the configured diagonal field of
// view and the actual runtime image size. focal_* are normalized focal lengths,
// pixel_focal_* are the same values expressed in pixels.
struct Intrinsics
{
    float focal_w = 1.f;
    float focal_h = 1.f;
    float fov_w = 0.f;
    float fov_h = 0.f;
    int width = 0;
    int height = 0;
    // Principal point as a fraction of the image size. A field of view puts it
    // at the centre; a calibration measures where it really is.
    float principal_w = 0.5f;
    float principal_h = 0.5f;

    float pixel_focal_x() const { return focal_w * 0.5f * float(width); }
    float pixel_focal_y() const { return focal_h * 0.5f * float(height); }
    float principal_x() const { return principal_w * float(width); }
    float principal_y() const { return principal_h * float(height); }
};

Intrinsics make_intrinsics(float diagonal_fov_deg, int width, int height);

// Intrinsics of one eye from a calibration: the focal lengths and the principal
// point in pixels of the whole eye image. The networks work on the 4:3 crop, so
// the crop origin moves the principal point into the crop. The focal lengths do
// not change, because a crop is not a scale.
Intrinsics make_intrinsics_from_calibration(double fx, double fy, double cx, double cy, int crop_x, int crop_y,
                                            int width, int height);

// First order correction of one eye's head centre for the rotation the
// calibration measured between the two lenses. `rotation_x`, `rotation_y`, and
// `rotation_z` are the right lens' Rodrigues rotation vector components, in
// radians.
void correct_lens_rotation(float rotation_x, float rotation_y, const Intrinsics& intrinsics, float& center_x,
                           float& center_y);
void correct_lens_rotation(float rotation_x, float rotation_y, float rotation_z, const Intrinsics& intrinsics,
                           float& center_x, float& center_y);

// Removes Brown-Conrady radial (k1, k2, k3) and tangential (p1, p2) lens
// distortion from a single pixel coordinate in the eye's working image.
void undistort_point(const Intrinsics& intrinsics, float k1, float k2, float p1, float p2, float k3,
                     float& center_x, float& center_y);

// Projects a camera space point into pixel coordinates. Returns false behind
// the camera.
bool project_to_pixel(const Vec3& camera_mm, const Intrinsics& intrinsics, float& pixel_x, float& pixel_y);

// Distance in millimetres estimated from the apparent head size of one view.
float monocular_depth_mm(float half_size_pixels, const Intrinsics& intrinsics);

// One depth reading against a tape measure: the distance the tracker printed
// and the distance the head actually was from the camera.
struct DepthScaleSample
{
    float measured_mm = 0.f;
    float reported_mm = 0.f;
};

// Ratio between the reported and the measured depth. A wrong eye field of view
// (and a wrong head size reference) scales every depth, it does not offset it,
// so the samples are fitted through the origin: reported = scale * measured.
// Returns false unless every sample is a positive distance.
bool depth_scale_from_samples(const DepthScaleSample* samples, int count, float& scale);

// Diagonal field of view that makes the reported depths equal the measured
// ones. Every depth is proportional to the configured focal length, and that
// focal length is half_diagonal / tan(fov / 2), so the corrected angle is
// 2 * atan(scale * tan(fov / 2)): the image size cancels out of the ratio.
bool fov_for_depth_scale(float configured_fov_deg, float scale, float& corrected_fov_deg);

// Distance between the two lenses implied by one station of a calibration: the
// head was `measured_depth_mm` from the camera and the pair reported
// `disparity_px` at that distance. fuse_eyes() computes
// depth = focal * baseline / disparity, so the same relation inverted gives the
// baseline. Returns false unless the distance, the disparity and the focal
// length derived from the field of view and the image size are all usable.
bool baseline_for_depth(float measured_depth_mm, float disparity_px, float diagonal_fov_deg,
                        int image_width, int image_height, float& baseline_mm);

// Fraction of the measurement's standard deviation that the rest smoothing
// passes through. A one pole filter with alpha = 1 - exp(-2 pi f dt) reduces the
// variance of white noise by alpha / (2 - alpha), so this is the square root of
// that. `smoothing` is the same 0..0.95 value PoseFilterSettings::smoothing
// holds, evaluated at the frame interval `dt_s` the tracker actually runs at.
bool filter_noise_gain(float smoothing, float dt_s, float& gain);

// Smoothing setting that brings jitter measured on the published pose down to
// `target_std_mm`. The measurement's own jitter is recovered from the published
// jitter and the smoothing that was in force, then the setting is solved for by
// bisection. The result is the lightest smoothing that reaches the target, so it
// costs as little lag as the measurement allows. Returns false without a usable
// input.
bool smoothing_for_jitter(float measured_std_mm, float current_smoothing, float target_std_mm,
                          float dt_s, float& smoothing);

struct BoundingBoxF
{
    float x = 0.f, y = 0.f, width = 0.f, height = 0.f;

    float center_x() const { return x + 0.5f * width; }
    float center_y() const { return y + 0.5f * height; }
    bool empty() const { return !(width > 0.f) || !(height > 0.f); }
};

// One eye's estimate of the head.
struct EyeObservation
{
    bool valid = false;
    // Rotation exactly as reported by the pose model, in image space. The
    // caller does not transform it; fuse_eyes() places it in network space.
    Quat rotation_image;
    // Head center in pixels of this eye's image.
    float center_x = 0.f;
    float center_y = 0.f;
    // The model's head size output, in pixels (roughly half the head height).
    float half_size_pixels = 0.f;
    float score = 0.f;
    // Fraction of the detected head box visible inside the working image (0..1).
    float visibility = 1.f;
    // True when this observation is a carried-over previous frame during a brief
    // single-eye pose failure rather than a fresh measurement.
    bool held = false;
    // Per-frame model uncertainty (from rotaxis_scales_tril and
    // pos_size_scales_tril when provided by the pose network). Zero means
    // unavailable, in which case fusion falls back to score * visibility.
    float rot_uncertainty_deg = 0.f;
    float pos_uncertainty_px = 0.f;
    float size_uncertainty_px = 0.f;
    // Refined head rectangle, in pixels, used to steer the next frame.
    BoundingBoxF box;
};

struct FusedPose
{
    Quat rotation;             // network space
    Vec3 position_camera_mm;   // camera space of the left eye
};

struct FusionDiagnostics
{
    float depth_left_mm = 0.f;
    float depth_right_mm = 0.f;
    float depth_stereo_mm = 0.f;
    float depth_fused_mm = 0.f;
    float disparity_px = 0.f;
    // Distance in pixels between the head centre one eye implies and the centre
    // the other eye reports.
    float stereo_residual_px = 0.f;
    float rotation_delta_deg = 0.f;
    float rot_uncertainty_deg = 0.f;
    bool stereo_used = false;
    bool uncertainty_used = false;
    bool eye_order_suspect = false;
};

// Projects an actively tracked eye's 3D head estimate into the other eye of a
// horizontal stereo pair and computes a ~2x smart-zoom 4:3 search ROI inside
// the target eye for fast localizer recovery. `source_is_left` is true when
// projecting left -> right, false when projecting right -> left.
bool predict_other_eye_search_roi(const EyeObservation& source,
                                  const Intrinsics& source_intrinsics,
                                  const Intrinsics& target_intrinsics,
                                  float baseline_mm,
                                  bool source_is_left,
                                  BoundingBoxF& search_roi);

// Pixel distance between the head centre the left view implies and the centre
// the right view reports, averaged with the same test the other way round so
// neither eye is favoured. Both views see one rigid head at `depth_mm`, so a
// healthy pair sits near zero, a persistent offset means the baseline or the
// field of view is off, and a spike means one of the two detections is bad.
bool stereo_centre_residual_px(const EyeObservation& left,
                               const Intrinsics& left_intrinsics,
                               const EyeObservation& right,
                               const Intrinsics& right_intrinsics,
                               float depth_mm,
                               float baseline_mm,
                               float& residual_px);

// Which eye the fusion kept when the pair disagreed, plus temporally smoothed
// eye-blend weights so noisy frame-to-frame uncertainty cannot bounce the pose
// between the two eyes' slight static offset and a recovered eye eases back in
// smoothly instead of popping.
struct StereoFusionState
{
    // 0 left, 1 right, -1 no choice yet.
    int preferred_eye = -1;
    bool weights_initialized = false;
    float smooth_w_rot_right = 0.5f;
    float smooth_w_pos_right = 0.5f;
    float smooth_w_size_right = 0.5f;
};

// Picks the eye to use alone and remembers it. The eye already in use keeps its
// turn while it is not worse than the other by more than `margin`, so only a
// clearly better estimate takes the choice over.
int choose_single_eye(float left_score, float right_score, float margin, StereoFusionState& state);

// Frames of agreement before the two halves of the composite are swapped. At
// sixty frames a second this is a fifth of a second of a tracked head: longer
// than a blink or a bad detection, short enough to feel immediate at startup.
constexpr int eye_swap_confirm_frames = 12;

// A composite whose halves are in the wrong order shows a negative disparity on
// every frame. Splitting it the other way round is the fix, but one frame is not
// evidence: a single swapped pair of detections looks the same. So the watch
// waits for a run of frames that agree, fires once, and then stays quiet so a
// wrong guess cannot flip the pair back and forth.
class EyeSwapWatch
{
public:
    // `swapped` is this frame's verdict. Returns true on the frame that completes
    // the run, and never again until reset().
    bool update(bool swapped);

    void reset();

    int consecutive() const { return consecutive_; }

private:
    int consecutive_ = 0;
    bool fired_ = false;
};

// Fuses the two eyes. Either observation may be invalid, in which case the
// remaining one is used on its own. The pair is also checked against itself: a
// rotation disagreement larger than a few degrees drops the worse scored eye for
// that frame, and the disparity only contributes as far as it agrees with the
// size based depth. Returns false when neither eye produced an observation.
bool fuse_eyes(const EyeObservation& left,
               const EyeObservation& right,
               const Intrinsics& left_intrinsics,
               const Intrinsics& right_intrinsics,
               float baseline_mm,
               float stereo_weight,
               StereoFusionState& state,
               FusedPose& pose,
               FusionDiagnostics& diagnostics);

// Adaptive low pass for the published pose: a one euro filter. The cutoff rises
// with the head's speed, so at rest the filter smooths exactly as much as the
// setting asks, and while the head moves it opens up instead of trailing behind
// it. That is what lets OpenTrack's own smoothing be turned down.
struct PoseFilterSettings
{
    // Strength at rest, 0 (off) to 0.95: the cutoff that reproduces this
    // smoothing at 60 frames a second.
    float smoothing = 0.5f;
    // Cutoff that each unit of speed adds, in Hz per mm/s and Hz per deg/s.
    // Tuned so fast yaw/pitch turns stay silky-smooth even under high-gain
    // cockpit curves (e.g. 4x yaw in Star Citizen) without needing Accela.
    float beta_linear = 0.02f;
    float beta_angular = 0.085f;
    // Fastest the published pose may travel, in mm/s and degrees per second. A
    // head does not get near these; a single frame whose estimate jumped does.
    // Zero disables the limit.
    float max_linear_speed_mm_s = 1500.f;
    float max_angular_speed_deg_s = 600.f;
    // Per-frame angular uncertainty from the pose model (degrees). When > 0,
    // frames significantly noisier than the running baseline attenuate their
    // filter gain automatically with zero added lag on crisp frames.
    float measurement_rot_uncertainty_deg = 0.f;
};

class PoseFilter
{
public:
    void reset();

    // Filters one fused pose. `dt_s` is the time since the previous call. The
    // first call after reset() and a nonsense `dt_s` pass through unchanged;
    // zero smoothing skips the low pass but still applies the pose step limits.
    FusedPose update(const FusedPose& input, float dt_s, const PoseFilterSettings& settings);

private:
    bool started_ = false;
    FusedPose stage1_;
    FusedPose state_;
    // Slow running average of the measurement. The speed that opens the filter is
    // taken from it rather than from the frame to frame difference, so a jittering
    // head reads as standing still.
    FusedPose slow_;
    bool slow_started_ = false;
    float smoothed_alpha_linear_ = 0.f;
    float smoothed_alpha_angular_ = 0.f;
    // Slow running baseline of measurement_rot_uncertainty_deg so spike
    // attenuation self-calibrates across models, stereo vs. mono, and lighting.
    float baseline_rot_unc_ = 0.f;
};

struct PoseEuler
{
    double yaw_deg = 0., pitch_deg = 0., roll_deg = 0.;
    double tx_cm = 0., ty_cm = 0., tz_cm = 0.;
};

// Position of the neck joint in network space: the head position with the neck
// offset applied along the head's own axes. This is the point centering refers
// to, and the point whose motion is published as TX/TY/TZ.
Vec3 neck_position_network(const FusedPose& pose, const Vec3& neck_offset_mm);

// The pose captured by the "Center" action. Everything published afterwards is
// expressed relative to it, so pressing Center makes the current pose exactly
// the origin: zero yaw/pitch/roll and zero TX/TY/TZ.
struct CenterReference
{
    bool valid = false;
    Quat rotation;             // network space head rotation when captured
    Vec3 position_network;     // neck position in network space when captured
};

CenterReference make_center_reference(const FusedPose& pose, const Vec3& neck_offset_mm);

// Applies the neck offset and converts to the values OpenTrack consumes.
// neck_offset_mm is expressed in network space, in the order of the neural net
// tracker's "offset fwd/up/right" controls: X points away from the user, the
// same direction camera depth is negative on, so a neck joint behind the face
// has a negative forward offset; Y is up; Z is the axis those controls call
// Right. Published T comes out as TX = -Z, TY = Y, TZ = -X, the mapping
// tracker-neuralnet's data() uses.
//
// Centering is a proper relative transform rather than a per-axis subtraction:
//   rotation = q_ref^-1 * q            (exactly the identity at the reference)
//   position = p_neck - p_neck_ref     (world aligned, so the axes stay fixed)
// Composing quaternions keeps the yaw/pitch/roll the head actually made instead
// of mixing them the way Euler angle subtraction does for large angles.
PoseEuler to_opentrack_pose(const FusedPose& pose, const Vec3& neck_offset_mm,
                            const CenterReference& center = {});

} // namespace ps4_stereo
