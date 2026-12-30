#pragma once

#include "api/plugin-api.hpp"
#include "calibration/calibration_profile.hpp"
#include "camera/camera_capture.hpp"
#include "image/gray_image.hpp"
#include "neuralnet/head_models.hpp"
#include "pose/afk_hold.hpp"
#include "pose/pose_math.hpp"
#include "stereo/stereo_frame_splitter.hpp"
#include "tracker/eye_tracking.hpp"
#include "tracker/ps4_stereo_settings.hpp"

#include <QLabel>
#include <QMutex>
#include <QPointer>

#include <fstream>
#include <QThread>

#include <atomic>
#include <memory>
#include <optional>
#include <string>

class QImage;

namespace ps4_stereo
{

struct TrackerStats
{
    int frame_width = 0, frame_height = 0;
    int channels = 0, stride = 0, channel_size = 0;
    int eye_width = 0, eye_height = 0;
    // Time the whole per frame path took: validation, gray conversion, splitting,
    // both eye updates and fusion. Not ONNX inference on its own.
    // fps is the processed-frame cadence, not a camera exposure rate.
    double fps = 0., processing_ms = 0.;
    // Time the backend made the capture loop wait for the next frame. One frame
    // interval means the camera paces the loop; near zero with a high frame rate
    // means queued frames are being worked through.
    double grab_wait_ms = 0.;
    float left_score = 0.f, right_score = 0.f;
    float depth_mm = 0.f, disparity_px = 0.f, rotation_delta_deg = 0.f;
    // Depth from the disparity alone, before it is blended with the head size
    // depth. Calibration against a tape measure has to use this one.
    float depth_stereo_mm = 0.f;
    float stereo_residual_px = 0.f;
    bool stereo_used = false;
    bool monocular_mode = false;
    bool extracted_left_eye = false;
    bool eye_order_suspect = false;
    // The two halves of the composite were in the wrong order, the tracker
    // swapped them itself, and they stay swapped for the rest of the run.
    bool eye_order_corrected = false;
    bool tracking = false;
    bool centered = false;
    // Both eyes have been without a head for longer than the idle timeout, so
    // the published pose is the centre pose rather than a stale one.
    bool afk = false;
    float lost_seconds = 0.f;
    // Pose as published to OpenTrack, after the neck offset and smoothing.
    double tx_cm = 0., ty_cm = 0., tz_cm = 0.;
    double yaw_deg = 0., pitch_deg = 0., roll_deg = 0.;
    QString message;
    // State of the saved calibration for this camera and mode: loaded, missing,
    // or measured for another feed.
    QString calibration_note;
};

class Tracker final : public ITracker
{
public:
    Tracker();
    ~Tracker() override;

    module_status start_tracker(QFrame* frame) override;
    void data(double* data) override;
    bool center() override;

    void stop();
    TrackerStats stats() const;

    // True while the instance exists. The dialog holds a raw pointer to the
    // tracker OpenTrack gave it, and that pointer outlives the tracker when the
    // module is stopped or replaced; this tells the two apart.
    static bool alive(const Tracker* tracker);

private:
    struct EyeTrack
    {
        std::optional<BoundingBoxF> roi;
        // The localizer's latest box: drawn in the preview, used to decide when the
        // localizer runs again, and the candidate a drifted pose box is moved to.
        std::optional<BoundingBoxF> localizer_roi;
        EyeObservation observation;
        float score = 0.f;
        int missed_frames = 0;
        int frames_since_localization = 0;
        // Consecutive frames whose pose box was rejected as a jump. A box the
        // network insists on is a head that really moved, so the gate gives way.
        int rejected_boxes = 0;
        // Consecutive localizer refreshes that pointed away from the pose box. One
        // loose detection must not move a working eye, so the box only follows
        // after this many in a row.
        int localizer_disagreements = 0;
        // The last real observation and its age. A single frame the network did
        // not answer is a gap to bridge, not a lost head.
        EyeObservation held;
        int held_frames = 0;
        // Latest ONNX Runtime error from this eye's networks, and how often it
        // has repeated. A failed inference looks exactly like a head that is not
        // there unless the error is kept.
        std::string network_error;
        int network_error_repeats = 0;
    };

    void capture_loop();
    QLabel* ensure_preview(QFrame* frame);
    bool ensure_eye_models(int eye_index, int threads, QString& error);
    void update_eye(int eye_index, const ImageView& image,
                    const std::optional<BoundingBoxF>& epipolar_hint = std::nullopt);
    void note_network_error(EyeTrack& eye, const std::string& error);
    void record_inference(EyeTrack& eye, bool answered, const std::string& error);
    QString network_error_message(const EyeTrack& eye) const;
    bool crop_eye(const ImageView& eye, ImageView& working, int crop[4]);
    PoseEuler publish_pose(const FusedPose& fused, float dt_s, bool monocular, float rot_uncertainty_deg = 0.f);
    // No fused pose this frame. Returns true when a pose was written, which
    // happens only once the idle hold has started easing to the centre.
    bool publish_lost(float dt_s, PoseEuler& published);
    void store_pose(const PoseEuler& pose);
    AfkSettings afk_settings() const;
    bool has_center_reference() const;
    void reset_center();
    void note_calibration(int composite_width, int composite_height);
    void note_mono_calibration(int eye_width, int eye_height);
    void use_calibration(const CalibrationProfile& profile, bool swapped);
    QImage render_preview(const EyeTrack& left, const EyeTrack& right, const QString& info);
    QImage render_preview_mono(const EyeTrack& eye, const QString& info);
    void set_message(const QString& message);

    Settings settings_;

    // Copied out of the settings bundle when tracking starts so the capture
    // thread never touches the options store.
    InputMode input_mode_ = InputMode::Auto;
    CompositeLayout layout_ = CompositeLayout::SideBySide;
    EyeOrder eye_order_ = EyeOrder::FirstIsLeft;
    // True when the halves are turned the other way round than the setting says,
    // because the disparity said the setting is wrong for this camera.
    bool auto_eye_order_ = false;
    // Consecutive frames that looked swapped; see EyeSwapWatch.
    EyeSwapWatch eye_swap_watch_;
    float eye_fov_deg_ = 56.f;
    float min_score_ = 0.5f;
    EyeTrackingThresholds thresholds_;
    float baseline_mm_ = 65.f;
    float stereo_weight_ = 0.6f;
    float offset_fwd_mm_ = 200.f;
    float offset_up_mm_ = 0.f;
    float offset_right_mm_ = 0.f;
    double smoothing_ = 0.5;
    bool afk_enabled_ = false;
    float afk_timeout_s_ = 5.f;
    bool auto_capture_ = true;
    QString pose_model_;
    CameraModeHint pscam_hint_{};
    bool pscam_hint_valid_ = false;
    bool is_ps4_camera_ = false;
    QString last_camera_name_;
    int stereo_eye_threads_ = 2;
    std::string localizer_path_;
    std::string pose_path_;
    bool models_loaded_[2]{ false, false };
    bool mode_initialized_ = false;
    bool active_monocular_ = false;
    bool active_extracted_left_ = false;

    CameraCapture camera_;
    HeadLocalizer localizers_[2];
    HeadPoseEstimator pose_estimators_[2];

    std::unique_ptr<QThread> worker_thread_;
    std::atomic_bool stopping_{ false };
    std::atomic_int seen_width_{ 0 };
    std::atomic_int seen_height_{ 0 };
    // Only ever touched from the GUI thread.
    QPointer<QLabel> preview_label_;
    // Guarded handle the capture thread copies before posting a panel. The
    // label is a child of OpenTrack's frame and may be destroyed at any time,
    // so the capture thread must not look at it.
    QMutex preview_mutex_;
    std::shared_ptr<QPointer<QLabel>> preview_target_;
    std::shared_ptr<std::atomic_bool> preview_visible_ = std::make_shared<std::atomic_bool>(true);

    // Per-eye grayscale buffers used only when the camera delivers multi-channel
    // frames (e.g. BGR). Cropping before grayscale skips discarded side margins
    // and lets both eyes convert in parallel.
    GrayImage eye_gray_[2];
    // The 4:3 crop of each eye, either a view directly into the 1-channel
    // composite frame or into eye_gray_[eye].
    ImageView eye_views_[2];
    // Thumbnails for the preview, refreshed whenever a panel is rendered.
    GrayImage preview_[2];
    Intrinsics intrinsics_[2];
    EyeTrack eyes_[2];

    mutable QMutex pose_mutex_;
    double pose_[6]{};

    mutable QMutex stats_mutex_;
    TrackerStats stats_;
    // Per frame numbers written to the file named by PS4_STEREO_STATS, so a
    // bench run can see what the module itself measured. Empty when unset.
    std::ofstream stats_log_;

    // Which eye the fusion keeps while the pair disagrees on rotation. Thread
    // local to the capture loop, reset when tracking starts.
    StereoFusionState fusion_state_;

    QMutex smooth_mutex_;
    PoseFilter filter_;

    // What is published when no frame finds a head. Reset with the filter, so a
    // restart never starts from a half-faded pose.
    AfkHold afk_;

    // Centering. OpenTrack asks through center(); the reference itself is
    // captured on the next fused frame so it always comes from a real detection.
    std::atomic_bool center_requested_{ false };
    mutable QMutex center_mutex_;
    CenterReference center_;

    // Calibration. The profile is read once at start; the match against the feed
    // is checked on the first frame, because only a frame says which mode the
    // camera really delivered.
    CalibrationProfile calibration_profile_;
    bool calibration_profile_loaded_ = false;
    QString calibration_profile_error_;
    bool calibration_checked_ = false;
    // Working crop inside each eye image, from crop_eye(), and the whole eye
    // size it sits in. A profile describes the whole eye, so the two must not be
    // confused.
    int crop_rect_[2][4]{};
    int eye_width_ = 0, eye_height_ = 0;
    // The saved calibration, once it has been checked against the feed. Its
    // pixels and its baseline then replace the ones this run guessed from the
    // field of view setting, because they were measured instead.
    bool calibration_active_ = false;
    Intrinsics calibrated_intrinsics_[2];
    // Brown-Conrady distortion terms (k1, k2, p1, p2, k3) per eye, ordered to
    // match left (0) and right (1) after any eye swap.
    float calibrated_distortion_[2][5]{};
    // The right lens' 3D Rodrigues rotation vector (rx, ry, rz) in radians,
    // already turned round if the profile describes the two eyes the other way
    // than this run splits them.
    float calibrated_rotation_[3]{};
};

} // namespace ps4_stereo
