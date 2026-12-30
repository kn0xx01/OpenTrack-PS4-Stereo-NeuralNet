#include "tracker/ps4_stereo_tracker.hpp"

#include "neuralnet/onnx_runtime.hpp"
#include "tracker/ps4_stereo_dialog.hpp"
#include "tracker/ps4_stereo_profile_path.hpp"

#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QImage>
#include <QLayoutItem>
#include <QSizePolicy>
#include <QMetaObject>
#include <QMutexLocker>
#include <QPainter>
#include <QPen>
#include <QPixmap>
#include <QVBoxLayout>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace ps4_stereo
{
namespace
{
constexpr const char* preview_object_name = "ps4-stereo-preview";

// The PS4 camera's composite and single-lens modes. Automatic capture uses
// these for PS4 Camera endpoints when PSCam4Win metadata is unavailable;
// non-PS4 cameras open in their own native default mode.
constexpr int default_composite_width = 2560;
constexpr int default_composite_height = 800;
constexpr int default_mono_width = 1280;
constexpr int default_mono_height = 800;
constexpr int default_composite_fps = 60;

// ITracker provides no translation helper of its own.
QString tr(const char* text)
{
    return QCoreApplication::translate("ps4_stereo::Tracker", text);
}

QString modules_directory()
{
    return OPENTRACK_BASE_PATH + QStringLiteral(OPENTRACK_LIBRARY_PATH);
}

QString models_directory()
{
    return modules_directory() + QStringLiteral("models");
}

QString resolve_model_path(const QString& model)
{
    if (model.isEmpty()) return {};
    if (QFileInfo(model).isAbsolute()) return model;
    return models_directory() + QLatin1Char('/') + model;
}

// Live Tracker instances, so the dialog can tell a stale pointer from a real
// one instead of calling into a destroyed object.
std::mutex g_alive_mutex;
std::vector<const Tracker*> g_alive_trackers;

void register_alive(const Tracker* tracker)
{
    std::lock_guard<std::mutex> lock(g_alive_mutex);
    g_alive_trackers.push_back(tracker);
}

void unregister_alive(const Tracker* tracker)
{
    std::lock_guard<std::mutex> lock(g_alive_mutex);
    g_alive_trackers.erase(std::remove(g_alive_trackers.begin(), g_alive_trackers.end(), tracker),
                           g_alive_trackers.end());
}

} // namespace

Tracker::Tracker()
{
    register_alive(this);
    settings_.b->reload();
}

Tracker::~Tracker()
{
    stop();
    unregister_alive(this);
}

bool Tracker::alive(const Tracker* tracker)
{
    if (!tracker) return false;
    std::lock_guard<std::mutex> lock(g_alive_mutex);
    return std::find(g_alive_trackers.begin(), g_alive_trackers.end(), tracker) != g_alive_trackers.end();
}

bool Tracker::ensure_eye_models(int eye_index, int threads, QString& err)
{
    if (eye_index < 0 || eye_index > 1) return false;
    if (models_loaded_[eye_index]) return true;

    std::string load_error;
    if (!localizers_[eye_index].load(localizer_path_, threads, load_error))
    {
        err = tr("The head localizer model could not be loaded from %1: %2")
                  .arg(models_directory(), QString::fromStdString(load_error));
        return false;
    }
    if (!pose_estimators_[eye_index].load(pose_path_, threads, load_error))
    {
        err = tr("The head pose model \"%1\" could not be loaded from %2: %3")
                  .arg(pose_model_, models_directory(), QString::fromStdString(load_error));
        return false;
    }
    models_loaded_[eye_index] = true;
    return true;
}

module_status Tracker::start_tracker(QFrame* frame)
{
    stop();
    if (!frame) return error(tr("OpenTrack did not provide a preview frame."));

    settings_.b->reload();

    input_mode_ = settings_.input_mode;
    layout_ = settings_.layout;
    eye_order_ = settings_.eye_order;
    eye_fov_deg_ = float(settings_.eye_fov_deg);
    min_score_ = float(settings_.min_score);
    thresholds_ = {};
    // The setting is the acquisition threshold; keeping an already tracked head
    // is allowed to go 30 % below it.
    thresholds_.acquire_score = min_score_;
    thresholds_.keep_score = 0.7f * min_score_;
    // Staggered across the two eyes (offset by half), so at most one eye runs
    // the localizer on any given frame instead of spiking every 5th frame.
    thresholds_.relocalize_frames = 10;
    baseline_mm_ = float(settings_.baseline_mm);
    stereo_weight_ = float(settings_.stereo_weight);
    offset_fwd_mm_ = float(settings_.offset_fwd_mm);
    offset_up_mm_ = float(settings_.offset_up_mm);
    offset_right_mm_ = float(settings_.offset_right_mm);
    smoothing_ = settings_.smoothing;
    afk_enabled_ = bool(settings_.afk_enabled);
    afk_timeout_s_ = float(std::max(1.0, double(settings_.afk_timeout_s)));
    auto_capture_ = bool(settings_.auto_mode);
    pose_model_ = settings_.pose_model;

    std::string load_error;
    if (!onnx::load(modules_directory().toUtf8().toStdString(), load_error))
        return error(QString::fromStdString(load_error));

    QString camera_name = settings_.camera_name;
    const std::vector<QString> available = video::camera_names();
    if (available.empty())
    {
        return error(tr("No camera devices are available through OpenTrack's video backend."));
    }
    if (std::find(available.begin(), available.end(), camera_name) == available.end())
        camera_name = available.front();

    last_camera_name_ = camera_name;
    is_ps4_camera_ = is_ps4_camera_name(camera_name);
    pscam_hint_ = {};
    pscam_hint_valid_ = pscam4win_mode_hint(camera_name, pscam_hint_);

    const int threads = std::clamp(int(settings_.num_threads), 1, 16);
    stereo_eye_threads_ = std::max(1, threads / 2);
    localizer_path_ = resolve_model_path(QStringLiteral("head-localizer.onnx")).toUtf8().toStdString();
    pose_path_ = resolve_model_path(pose_model_).toUtf8().toStdString();
    models_loaded_[0] = false;
    models_loaded_[1] = false;

    // Predict whether both eyes will be needed at startup so monocular runs
    // (regular webcams, PSCam4Win single-eye, or Monocular mode) skip loading
    // the second session and give the single eye the full thread budget. If an
    // Auto run unexpectedly receives a wide SBS frame, eye 1 loads lazily.
    const bool expect_stereo = input_mode_ == InputMode::Stereo
        || (input_mode_ == InputMode::Auto && is_ps4_camera_ && (!pscam_hint_valid_ || pscam_hint_.side_by_side));

    QString model_error;
    if (!ensure_eye_models(0, expect_stereo ? stereo_eye_threads_ : threads, model_error))
        return error(model_error);
    if (expect_stereo && !ensure_eye_models(1, stereo_eye_threads_, model_error))
        return error(model_error);

    // Choose capture geometry. In automatic mode:
    //  * An unambiguous PSCam4Win mode hint is freshest for PS4 Camera endpoints.
    //  * Otherwise reuse the last delivered size only when it came from this
    //    exact camera.
    //  * Otherwise PS4 cameras ask for 2560x800 (or 1280x800 in Monocular mode)
    //    and regular webcams ask for (0, 0) so the driver picks its native size.
    int request_width = int(settings_.requested_width);
    int request_height = int(settings_.requested_height);
    int request_fps = int(settings_.requested_fps);
    if (request_fps <= 0) request_fps = default_composite_fps;

    if (auto_capture_)
    {
        const bool same_cached_camera = QString(settings_.detected_camera) == camera_name;
        const int seen_width = same_cached_camera ? int(settings_.detected_width) : 0;
        const int seen_height = same_cached_camera ? int(settings_.detected_height) : 0;

        if (pscam_hint_valid_)
        {
            request_width = pscam_hint_.width;
            request_height = pscam_hint_.height;
            request_fps = pscam_hint_.fps;
            if (pscam_hint_.side_by_side) layout_ = CompositeLayout::SideBySide;
        }
        else if (seen_width > 0 && seen_height > 0)
        {
            request_width = seen_width;
            request_height = seen_height;
        }
        else if (is_ps4_camera_)
        {
            if (input_mode_ == InputMode::Monocular)
            {
                request_width = default_mono_width;
                request_height = default_mono_height;
            }
            else
            {
                request_width = default_composite_width;
                request_height = default_composite_height;
            }
        }
        else
        {
            request_width = 0;
            request_height = 0;
        }
    }

    if (!camera_.start(camera_name, request_width, request_height, request_fps, bool(settings_.use_mjpeg), false,
                       auto_capture_, model_error))
    {
        return error(model_error);
    }

    seen_width_ = 0;
    seen_height_ = 0;
    mode_initialized_ = false;
    active_monocular_ = false;
    active_extracted_left_ = false;
    preview_visible_->store(true, std::memory_order_relaxed);
    eyes_[0] = {};
    eyes_[1] = {};
    eyes_[1].frames_since_localization = thresholds_.relocalize_frames / 2;

    ensure_preview(frame);

    {
        QMutexLocker lock(&pose_mutex_);
        for (double& value : pose_) value = 0.;
    }
            {
            QMutexLocker lock(&smooth_mutex_);
            filter_.reset();
        }
    afk_.reset();
    fusion_state_ = {};
    auto_eye_order_ = false;
    eye_swap_watch_.reset();
    // A saved calibration belongs to one camera and one capture mode. It is
    // read here, once, and checked against the delivered frame below: a missing
    // profile is a normal first run, not an error.
    calibration_profile_ = {};
    calibration_profile_loaded_ = false;
    calibration_profile_error_.clear();
    calibration_checked_ = false;
    calibration_active_ = false;
    {
        const QString path = calibration_profile_path();
        if (path.isEmpty())
            calibration_profile_error_ = tr("No per user folder, so no calibration profile can be read.");
        else if (!QFileInfo::exists(path))
            calibration_profile_error_ = tr("No calibration profile yet: %1").arg(QDir::toNativeSeparators(path));
        else
        {
            std::string error;
            if (calibration_profile_.load(path.toStdString(), error))
                calibration_profile_loaded_ = true;
            else
                calibration_profile_error_ = QString::fromStdString(error);
        }
    }

    reset_center();
    {
        QMutexLocker lock(&stats_mutex_);
        stats_ = {};
        stats_.message = tr("Waiting for frames.");
        stats_.calibration_note = calibration_profile_loaded_
            ? tr("Calibration profile loaded; checking it against the feed.")
            : calibration_profile_error_;
    }

    // A bench run can ask for the module's own per frame numbers.
    if (!stats_log_.is_open())
    {
        const QByteArray stats_path = qgetenv("PS4_STEREO_STATS");
        if (!stats_path.isEmpty()) stats_log_.open(stats_path.constData(), std::ios::out | std::ios::trunc);
    }

    stopping_ = false;
    worker_thread_ = std::unique_ptr<QThread>(QThread::create([this] { capture_loop(); }));
    worker_thread_->start();
    return status_ok();
}

QLabel* Tracker::ensure_preview(QFrame* frame)
{
    auto* layout = qobject_cast<QBoxLayout*>(frame->layout());
    if (!layout)
    {
        auto* created = new QVBoxLayout(frame);
        created->setContentsMargins(0, 0, 0, 0);
        layout = created;
    }

    // The frame must hold exactly one preview: drop widgets an earlier run left
    // behind, and re-add our own at the end so start/stop never stacks them.
    for (int index = layout->count(); index-- > 0;)
    {
        QLayoutItem* item = layout->itemAt(index);
        QWidget* widget = item ? item->widget() : nullptr;
        if (!widget) continue;
        if (widget == preview_label_.data() || widget->objectName() == QLatin1String(preview_object_name))
        {
            layout->removeWidget(widget);
            if (widget != preview_label_.data()) delete widget;
        }
    }

    QLabel* label = preview_label_.data();
    if (!label)
    {
        label = new QLabel(frame);
        label->setObjectName(QString::fromLatin1(preview_object_name));
        label->setAlignment(Qt::AlignCenter);
        // The video frame is usually narrower than the two eye images put next
        // to each other; a large hard minimum would scale the pixmap wider than
        // the frame and push the right eye out of view.
        label->setMinimumSize(160, 90);
        label->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Ignored);
        preview_label_ = label;
    }

    layout->addWidget(label);
    label->setPixmap(QPixmap());
    label->setText(tr("Starting PS4 stereo camera…"));

    {
        QMutexLocker lock(&preview_mutex_);
        preview_target_ = std::make_shared<QPointer<QLabel>>(label);
    }
    return label;
}

bool Tracker::crop_eye(const ImageView& eye, ImageView& working, int crop_box[4])
{
    int x = 0, y = 0, width = 0, height = 0;
    center_crop_for_aspect(eye, 4, 3, x, y, width, height);
    width -= width % 4;
    height -= height % 4;
    if (width < 16 || height < 16) return false;

    crop_box[0] = x;
    crop_box[1] = y;
    crop_box[2] = width;
    crop_box[3] = height;

    // The working image is the 4:3 view itself, not a smaller copy of it: both
    // networks rescale their own input, so an intermediate image only cost a
    // full pass over the frame and resampled the same pixels twice.
    // subview() materializes stride from eye.row_bytes() so packed monocular
    // frames (stride == 0) keep their full row pitch after cropping.
    const ImageView crop = eye.subview(x, y, width, height);
    if (!crop.valid()) return false;

    working = crop;
    return true;
}

void Tracker::note_network_error(EyeTrack& eye, const std::string& error)
{
    // ONNX Runtime failures read exactly like a detection miss from the outside,
    // so the last one is kept for the status line. The same string repeating is
    // counted instead of stored again: a broken provider fails sixty times a
    // second, and the message has to stay readable.
    if (error.empty()) return;
    if (error == eye.network_error)
        ++eye.network_error_repeats;
    else
    {
        eye.network_error = error;
        eye.network_error_repeats = 1;
    }
}

void Tracker::record_inference(EyeTrack& eye, bool answered, const std::string& error)
{
    // One run either answered or failed. An answer proves the runtime is working
    // again, so an error from an earlier frame must not keep the status line
    // claiming a failure that is over. A run that neither answered nor explained
    // itself proves nothing and leaves the last error standing.
    if (!error.empty())
        note_network_error(eye, error);
    else if (answered)
    {
        eye.network_error.clear();
        eye.network_error_repeats = 0;
    }
}

QString Tracker::network_error_message(const EyeTrack& eye) const
{
    if (eye.network_error.empty()) return QString();

    const QString error = QString::fromStdString(eye.network_error);
    return eye.network_error_repeats > 1
        ? tr("The neural network failed: %1 (repeated %2 times)").arg(error).arg(eye.network_error_repeats)
        : tr("The neural network failed: %1").arg(error);
}

void Tracker::update_eye(int eye_index, const ImageView& image, const std::optional<BoundingBoxF>& epipolar_hint)
{
    EyeTrack& eye = eyes_[eye_index];
    HeadLocalizer& localizer = localizers_[eye_index];
    HeadPoseEstimator& pose_estimator = pose_estimators_[eye_index];

    // A missing network answer is bridged for the whole retry window, and a box
    // the network keeps insisting on is taken as real motion after this many
    // rejections in a row.
    constexpr int kHoldFrames = 3;
    constexpr int kRejectedBoxesBeforeAccepting = 2;
    // The localizer is the looser of the two nets, so a box that disagrees once is
    // more likely to be its mistake than a drifted pose box.
    constexpr int kLocalizerRefreshesBeforeReanchoring = 2;

    eye.observation = {};
    ++eye.frames_since_localization;
    ++eye.held_frames;

    std::string model_error;
    bool acquired = false;
    bool localized = false;

    if (!eye.roi)
    {
        // Nothing to steer a patch with, so this is the one place the localizer
        // hands out a box. When the other stereo eye is locked, alternate
        // between a 2x smart-zoom epipolar search window (double face resolution
        // for fast recovery after extreme turns) and a full-frame search.
        float score = 0.f;
        BoundingBoxF box;
        if (epipolar_hint && (eye.frames_since_localization % 2) == 0)
            localized = localizer.run_roi(image, *epipolar_hint, score, box, model_error);
        else
            localized = localizer.run(image, score, box, model_error);
        if (localized)
        {
            eye.frames_since_localization = eye_index == 1 ? thresholds_.relocalize_frames / 2 : 0;
            eye.score = score;
            if (localizer_score_passes(score, false, thresholds_) && box_is_acquirable(box, image.width, thresholds_))
            {
                eye.roi = box;
                eye.localizer_roi = box;
                eye.missed_frames = 0;
                eye.rejected_boxes = 0;
                eye.localizer_disagreements = 0;
                acquired = true;
            }
        }
        record_inference(eye, localized, model_error);
        if (!eye.roi)
        {
            eye.held = {};
            eye.held_frames = 0;
            return;
        }
    }
    else if (!eye.localizer_roi || relocalization_due(eye.frames_since_localization, thresholds_))
    {
        // A tracked eye keeps its own box: this run refreshes the reported score and
        // the box drawn in the preview, and it is the only witness to a pose box
        // that has crept off the head — the jump gate below only measures change
        // between two frames, so slow drift never trips it. Following every run
        // would jog the pose, because the localizer's whole-image box is the looser
        // of the two, and one loose detection would yank a working eye; two runs in
        // a row have to point elsewhere first.
        float score = 0.f;
        BoundingBoxF box;
        bool refreshed = false;
        localized = localizer.run(image, score, box, model_error);
        if (localized)
        {
            eye.frames_since_localization = 0;
            eye.score = score;
            if (localizer_score_passes(score, true, thresholds_) && box_is_acquirable(box, image.width, thresholds_))
            {
                eye.localizer_roi = box;
                refreshed = true;
            }
        }
        record_inference(eye, localized, model_error);
        if (refreshed && !localizer_agrees_with_pose_box(*eye.roi, *eye.localizer_roi, thresholds_))
        {
            if (++eye.localizer_disagreements >= kLocalizerRefreshesBeforeReanchoring)
            {
                // The head is where the localizer says and the pose patch has been
                // fitting something else: move the box and let the pose network
                // re-fit around it. Nothing was given up, so the eye keeps its
                // held observation across the change.
                eye.roi = *eye.localizer_roi;
                eye.rejected_boxes = 0;
                eye.localizer_disagreements = 0;
                // The box is the localizer's own now, so the next pose answer has
                // nothing to be gated against; waiting the jump gate out would
                // cost two rejected frames for nothing.
                acquired = true;
            }
        }
        else
            eye.localizer_disagreements = 0;
        // A localizer that sees nothing there is not proof that the head is gone;
        // the pose network on the box is. Only it gives the eye up.
    }

    // The next run has to speak for itself, so a pose failure is not reported
    // with the localizer's error string left over from above.
    model_error.clear();

    EyeObservation observation;
    const bool posed = pose_estimator.run(image, *eye.roi, observation, model_error);
    record_inference(eye, posed, model_error);
    if (!posed)
    {
        // One bad frame is normal at sixty frames a second, so the same box is
        // retried for a few frames before the eye gives the head up.
        ++eye.missed_frames;
        if (pose_failure_gives_up(eye.missed_frames, thresholds_))
        {
            eye.roi.reset();
            eye.localizer_roi.reset();
            eye.missed_frames = 0;
            eye.rejected_boxes = 0;
            eye.localizer_disagreements = 0;
            eye.held = {};
            eye.held_frames = 0;
        }
        else if (eye.held.valid && eye.held_frames <= kHoldFrames)
        {
            // Report the previous answer over a dual-eye gap, marked as held so
            // fuse_eyes() does not pair a frozen eye against a moving live eye.
            eye.observation = eye.held;
            eye.observation.held = true;
        }
        return;
    }
    eye.missed_frames = 0;

    observation.score = eye.score;
    observation.held = false;
    if (!observation.box.empty() && image.width > 0 && image.height > 0)
    {
        const float vis_w = std::max(0.f, std::min(observation.box.x + observation.box.width, float(image.width))
                                              - std::max(observation.box.x, 0.f));
        const float vis_h = std::max(0.f, std::min(observation.box.y + observation.box.height, float(image.height))
                                              - std::max(observation.box.y, 0.f));
        const float area = observation.box.width * observation.box.height;
        observation.visibility = area > 1e-3f ? std::clamp((vis_w * vis_h) / area, 0.f, 1.f) : 1.f;
    }
    eye.observation = observation;
    eye.held = observation;
    eye.held_frames = 0;

    if (observation.box.empty()) return;
    // A box that was just acquired or just re-anchored is the localizer's own, so
    // there is no comparable pose box to gate it against; gating it would lock the
    // eye onto that box.
    if (acquired)
    {
        eye.roi = observation.box;
        eye.rejected_boxes = 0;
    }
    else if (accept_pose_box(*eye.roi, observation.box, image.width, image.height, thresholds_))
    {
        // Motion-adaptive ROI damping: lock the crop patch tightly at rest
        // (<1.5% box shift) to break the pixel-resampling pitch/Z feedback
        // loop, and ramp smoothly to 0.50 during real head turns.
        const float ref_size = std::max(1.f, std::max(eye.roi->width, eye.roi->height));
        const float box_delta = std::max({ std::fabs(observation.box.x - eye.roi->x),
                                           std::fabs(observation.box.y - eye.roi->y),
                                           std::fabs(observation.box.width - eye.roi->width),
                                           std::fabs(observation.box.height - eye.roi->height) })
                              / ref_size;
        const float t = std::clamp((box_delta - 0.015f) / (0.06f - 0.015f), 0.f, 1.f);
        const float roi_blend = 0.08f + t * (0.50f - 0.08f);

        BoundingBoxF smoothed;
        smoothed.x = eye.roi->x + roi_blend * (observation.box.x - eye.roi->x);
        smoothed.y = eye.roi->y + roi_blend * (observation.box.y - eye.roi->y);
        smoothed.width = eye.roi->width + roi_blend * (observation.box.width - eye.roi->width);
        smoothed.height = eye.roi->height + roi_blend * (observation.box.height - eye.roi->height);
        eye.roi = smoothed;
        eye.rejected_boxes = 0;
    }
    else if (++eye.rejected_boxes >= kRejectedBoxesBeforeAccepting)
    {
        // The network has said the same new thing for several frames in a row, so
        // the head moved faster than the gate allows for rather than the fit being
        // wrong. Following it beats tracking a stale box until the head leaves it.
        eye.roi = observation.box;
        eye.rejected_boxes = 0;
    }
    else
        // The fit jumped: keep the last good box and drop the localizer's, so the
        // next frame runs the localizer again and the preview stops drawing a box
        // that may no longer be where the head is.
        eye.localizer_roi.reset();
}

PoseEuler Tracker::publish_pose(const FusedPose& fused_input, float dt_s, bool monocular, float rot_uncertainty_deg)
{
    FusedPose fused;
    {
        QMutexLocker lock(&smooth_mutex_);
        PoseFilterSettings filter_settings;
        filter_settings.smoothing = float(smoothing_);
        filter_settings.measurement_rot_uncertainty_deg = rot_uncertainty_deg;
        if (monocular)
        {
            // Single-eye noise is slightly higher than dual-eye average, so
            // open velocity gain more gently for smooth turns.
            filter_settings.beta_angular = 0.055f;
            filter_settings.beta_linear = 0.014f;
            filter_settings.max_angular_speed_deg_s = 380.f;
            filter_settings.max_linear_speed_mm_s = 1000.f;
        }
        else
        {
            filter_settings.beta_angular = 0.055f;
            filter_settings.beta_linear = 0.015f;
            filter_settings.max_angular_speed_deg_s = 450.f;
            filter_settings.max_linear_speed_mm_s = 1200.f;
        }
        fused = filter_.update(fused_input, dt_s, filter_settings);
    }

    const Vec3 offset{ offset_fwd_mm_, offset_up_mm_, offset_right_mm_ };

    // A centering request is honoured on the next frame with a real detection,
    // and the reference comes from the smoothed pose this frame publishes, so
    // the frame that centres reports exactly zero and there is no jump back on
    // the following frames.
    const bool center_now = center_requested_.exchange(false);
    CenterReference center;
    {
        QMutexLocker lock(&center_mutex_);
        if (center_now) center_ = make_center_reference(fused, offset);
        center = center_;
    }

    const PoseEuler result = to_opentrack_pose(fused, offset, center);

    // A head is being followed, so the idle hold is either off, or on its way
    // back in from the centre pose it was left at.
    const AfkHold::Output output = afk_.update(true, result, dt_s, afk_settings());
    store_pose(output.pose);
    return output.pose;
}

bool Tracker::publish_lost(float dt_s, PoseEuler& published)
{
    // Nothing was measured this frame. The hold decides whether to publish at
    // all: before the timeout this is the old behaviour, and nothing is written.
    const AfkHold::Output output = afk_.update(false, PoseEuler{}, dt_s, afk_settings());
    if (!output.publish) return false;

    store_pose(output.pose);
    published = output.pose;
    return true;
}

void Tracker::store_pose(const PoseEuler& pose)
{
    QMutexLocker lock(&pose_mutex_);
    pose_[TX] = pose.tx_cm;
    pose_[TY] = pose.ty_cm;
    pose_[TZ] = pose.tz_cm;
    pose_[Yaw] = pose.yaw_deg;
    pose_[Pitch] = pose.pitch_deg;
    pose_[Roll] = pose.roll_deg;
}

AfkSettings Tracker::afk_settings() const
{
    AfkSettings settings;
    settings.enabled = afk_enabled_;
    settings.timeout_s = afk_timeout_s_;
    return settings;
}

void Tracker::set_message(const QString& message)
{
    QMutexLocker lock(&stats_mutex_);
    stats_.message = message;
}

void Tracker::note_calibration(int composite_width, int composite_height)
{
    CalibrationTarget current;
    current.composite_width = composite_width;
    current.composite_height = composite_height;
    current.eye_width = eye_width_;
    current.eye_height = eye_height_;
    current.crop_width = crop_rect_[0][2];
    current.crop_height = crop_rect_[0][3];
    current.layout = layout_;
    // A profile describes what the two cameras are, so a self corrected eye
    // order counts as the order the feed really has.
    current.eye_order = auto_eye_order_
        ? (eye_order_ == EyeOrder::FirstIsLeft ? EyeOrder::FirstIsRight : EyeOrder::FirstIsLeft)
        : eye_order_;

    QString note;
    bool applied = false;
    if (calibration_profile_loaded_)
    {
        const std::string why = calibration_profile_.mismatch(current);
        if (why.empty())
        {
            use_calibration(calibration_profile_, false);
            note = tr("Calibration: %1. In use for this run.")
                       .arg(QString::fromStdString(calibration_profile_.describe()));
            applied = true;
        }
        else
        {
            CalibrationTarget flipped = current;
            flipped.eye_order =
                current.eye_order == EyeOrder::FirstIsLeft ? EyeOrder::FirstIsRight : EyeOrder::FirstIsLeft;

            if (calibration_profile_.mismatch(flipped).empty())
            {
                use_calibration(calibration_profile_, true);
                note = tr("Calibration: %1. Measured with the other eye split, so the two eyes are exchanged.")
                           .arg(QString::fromStdString(calibration_profile_.describe()));
                applied = true;
            }
            else
                note = tr("The calibration profile does not fit this feed: %1.")
                           .arg(QString::fromStdString(why));
        }
    }

    // Fall back to the baked-in PS4 Camera measurements (2560x800 / 1280x400)
    // whenever no per-user profile fits this feed, and only for PS4 Camera feeds.
    if (!applied)
    {
        CalibrationProfile builtin;
        if (is_ps4_camera_ && builtin_ps4_calibration_profile(current, builtin))
        {
            const bool swapped = builtin.target.eye_order != current.eye_order;
            use_calibration(builtin, swapped);
            note = tr("Built-in PS4 calibration (%1). In use for this run.")
                       .arg(QString::fromStdString(builtin.describe()));
        }
        else if (note.isEmpty())
            note = !calibration_profile_error_.isEmpty() ? calibration_profile_error_ : tr("No calibration profile yet.");
    }

    QMutexLocker lock(&stats_mutex_);
    stats_.calibration_note = note;
}

void Tracker::note_mono_calibration(int eye_width, int eye_height)
{
    calibration_active_ = false;
    QString note;

    if (is_ps4_camera_)
    {
        EyeIntrinsics mono_eye;
        std::string desc;
        if (builtin_ps4_mono_intrinsics(eye_width, eye_height, mono_eye, desc))
        {
            const Intrinsics intr = make_intrinsics_from_calibration(
                mono_eye.fx, mono_eye.fy, mono_eye.cx, mono_eye.cy, crop_rect_[0][0], crop_rect_[0][1],
                crop_rect_[0][2], crop_rect_[0][3]);
            if (intr.fov_w > 0.f)
            {
                calibrated_intrinsics_[0] = intr;
                calibrated_distortion_[0][0] = float(mono_eye.k1);
                calibrated_distortion_[0][1] = float(mono_eye.k2);
                calibrated_distortion_[0][2] = float(mono_eye.p1);
                calibrated_distortion_[0][3] = float(mono_eye.p2);
                calibrated_distortion_[0][4] = float(mono_eye.k3);
                calibration_active_ = true;
                note = tr("Built-in PS4 mono lens (%1).").arg(QString::fromStdString(desc));
            }
        }
    }

    if (note.isEmpty())
    {
        note = active_extracted_left_
            ? tr("Monocular (left eye from SBS) · Lens FOV %1°.").arg(double(eye_fov_deg_), 0, 'f', 1)
            : tr("Monocular (single camera) · Lens FOV %1°.").arg(double(eye_fov_deg_), 0, 'f', 1);
    }

    QMutexLocker lock(&stats_mutex_);
    stats_.calibration_note = note;
}

void Tracker::use_calibration(const CalibrationProfile& profile, bool swapped)
{
    // A profile describes pixels of the whole eye; the networks work on the 4:3
    // crop, so the principal point moves with the crop and the focal lengths do
    // not.
    const EyeIntrinsics& first = swapped ? profile.right : profile.left;
    const EyeIntrinsics& second = swapped ? profile.left : profile.right;

    const Intrinsics left = make_intrinsics_from_calibration(first.fx, first.fy, first.cx, first.cy, crop_rect_[0][0],
                                                             crop_rect_[0][1], crop_rect_[0][2], crop_rect_[0][3]);
    const Intrinsics right = make_intrinsics_from_calibration(second.fx, second.fy, second.cx, second.cy,
                                                              crop_rect_[1][0], crop_rect_[1][1], crop_rect_[1][2],
                                                              crop_rect_[1][3]);
    // An unusable calibration leaves the field of view at zero; the focal length
    // keeps its harmless default and cannot be used as the sign of one.
    if (!(left.fov_w > 0.f) || !(right.fov_w > 0.f)) return;

    calibrated_intrinsics_[0] = left;
    calibrated_intrinsics_[1] = right;

    calibrated_distortion_[0][0] = float(first.k1);
    calibrated_distortion_[0][1] = float(first.k2);
    calibrated_distortion_[0][2] = float(first.p1);
    calibrated_distortion_[0][3] = float(first.p2);
    calibrated_distortion_[0][4] = float(first.k3);

    calibrated_distortion_[1][0] = float(second.k1);
    calibrated_distortion_[1][1] = float(second.k2);
    calibrated_distortion_[1][2] = float(second.p1);
    calibrated_distortion_[1][3] = float(second.p2);
    calibrated_distortion_[1][4] = float(second.k3);

    // Exchanging the two eyes turns the relative 3D rotation round with them.
    const float sign = swapped ? -1.f : 1.f;
    calibrated_rotation_[0] = sign * float(profile.stereo.rotation[0]);
    calibrated_rotation_[1] = sign * float(profile.stereo.rotation[1]);
    calibrated_rotation_[2] = sign * float(profile.stereo.rotation[2]);
    calibration_active_ = true;
    baseline_mm_ = float(profile.stereo.baseline_mm());
}

void Tracker::capture_loop()
{
    using clock = std::chrono::steady_clock;

    auto last_frame_time = clock::now();
    auto last_render = last_frame_time;
    double smoothed_fps = 0.;
    double smoothed_grab_ms = 0.;

    // Persistent worker for the right eye so both eyes convert/localize/pose
    // concurrently without per-frame thread creation overhead.
    std::mutex right_mutex;
    std::condition_variable right_cv;
    bool right_start = false;
    bool right_done = false;
    bool right_quit = false;
    ImageView right_crop_job{};
    std::optional<BoundingBoxF> right_epipolar_job;
    bool right_needs_gray = false;
    GrayConversion right_gray_status = GrayConversion::Ok;

    std::thread right_thread([&] {
        for (;;)
        {
            ImageView crop_view;
            std::optional<BoundingBoxF> epipolar_hint;
            bool needs_gray = false;
            {
                std::unique_lock<std::mutex> lock(right_mutex);
                right_cv.wait(lock, [&] { return right_start || right_quit; });
                if (right_quit) return;
                crop_view = right_crop_job;
                epipolar_hint = right_epipolar_job;
                needs_gray = right_needs_gray;
                right_start = false;
            }

            GrayConversion status = GrayConversion::Ok;
            if (needs_gray)
            {
                status = to_gray(crop_view, eye_gray_[1]);
                if (status == GrayConversion::Ok) eye_views_[1] = view_of(eye_gray_[1]);
            }
            else
                eye_views_[1] = crop_view;

            if (status == GrayConversion::Ok) update_eye(1, eye_views_[1], epipolar_hint);

            {
                std::lock_guard<std::mutex> lock(right_mutex);
                right_gray_status = status;
                right_done = true;
            }
            right_cv.notify_one();
        }
    });

    struct RightThreadGuard
    {
        std::mutex& mutex;
        std::condition_variable& cv;
        bool& quit;
        std::thread& thread;
        ~RightThreadGuard()
        {
            {
                std::lock_guard<std::mutex> lock(mutex);
                quit = true;
            }
            cv.notify_one();
            if (thread.joinable()) thread.join();
        }
    } right_guard{ right_mutex, right_cv, right_quit, right_thread };

    // A missing or unusable camera frame is still time without a head. Keep the
    // idle-return timer and published output moving even while the backend is
    // returning bad frames instead of valid images.
    auto advance_lost_state = [&](clock::time_point now) {
        const double dt = std::chrono::duration<double>(now - last_frame_time).count();
        last_frame_time = now;

        PoseEuler published;
        const bool published_now = publish_lost(float(dt), published);
        QMutexLocker lock(&stats_mutex_);
        stats_.tracking = false;
        stats_.afk = afk_.weight() <= 0.f;
        stats_.lost_seconds = afk_.lost_seconds();
        if (published_now)
        {
            stats_.tx_cm = published.tx_cm;
            stats_.ty_cm = published.ty_cm;
            stats_.tz_cm = published.tz_cm;
            stats_.yaw_deg = published.yaw_deg;
            stats_.pitch_deg = published.pitch_deg;
            stats_.roll_deg = published.roll_deg;
        }
    };

    while (!stopping_)
    {
        // How long the backend made us wait. At sixty frames a second this is one
        // frame interval while the camera paces the loop; if it collapses to near
        // zero while the reported frame rate climbs past the camera's, the backend
        // is handing over queued frames and the tracker is working on stale ones.
        const auto grab_start = clock::now();
        const video::frame* frame = camera_.grab();
        const double grab_wait_ms =
            std::chrono::duration<double, std::milli>(clock::now() - grab_start).count();
        if (!frame)
        {
            set_message(tr("The camera did not deliver a frame; tracking loss handling is active."));
            advance_lost_state(clock::now());
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            continue;
        }

        const auto frame_start = clock::now();

        ImageView composite;
        composite.data = reinterpret_cast<const uint8_t*>(frame->data);
        composite.width = frame->width;
        composite.height = frame->height;
        composite.stride = frame->stride;
        composite.channels = frame->channels;
        composite.channel_size = frame->channel_size;

        // Everything downstream sizes buffers from these fields, so a nonsense
        // geometry has to be refused before anything is allocated or read. The
        // row stride is part of that contract: valid() refuses a negative one and
        // one too short to hold a packed row, which are the only ways the row
        // arithmetic below can leave the buffer the camera handed over.
        if (!composite.valid() || composite.width > 8192 || composite.height > 8192 || composite.channels > 4
            || composite.channel_size > 2)
        {
            set_message(tr("The camera delivered an unusable frame (%1×%2, %3 channels of %4 bytes, stride %5).")
                            .arg(frame->width)
                            .arg(frame->height)
                            .arg(frame->channels)
                            .arg(frame->channel_size)
                            .arg(frame->stride));
            advance_lost_state(clock::now());
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }

        if (seen_width_.load(std::memory_order_relaxed) == 0)
        {
            seen_width_.store(frame->width, std::memory_order_relaxed);
            seen_height_.store(frame->height, std::memory_order_relaxed);
        }

        const FeedModeDecision feed = resolve_feed_mode(input_mode_, layout_, frame->width, frame->height,
                                                        pscam_hint_valid_, pscam_hint_.side_by_side);
        if (!mode_initialized_ || feed.monocular != active_monocular_
            || feed.extract_left_from_composite != active_extracted_left_)
        {
            mode_initialized_ = true;
            active_monocular_ = feed.monocular;
            active_extracted_left_ = feed.extract_left_from_composite;
            calibration_checked_ = false;
            calibration_active_ = false;
            if (active_monocular_) eyes_[1] = {};
        }

        const bool needs_gray = !(composite.channels == 1 && composite.channel_size == 1);

        FusedPose fused;
        FusionDiagnostics diagnostics;
        bool fused_ok = false;

        if (feed.monocular)
        {
            ImageView source_eye = composite;
            if (feed.extract_left_from_composite)
            {
                EyeViews eyes;
                if (!split_composite(composite, feed.layout, eye_order_, eyes))
                {
                    set_message(tr("The %1 frame %2×%3 cannot be split to extract the left eye.")
                                    .arg(QString::fromLatin1(describe(feed.layout)))
                                    .arg(frame->width)
                                    .arg(frame->height));
                    advance_lost_state(clock::now());
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    continue;
                }
                source_eye = eyes.left;
            }

            eye_width_ = source_eye.width;
            eye_height_ = source_eye.height;
            ImageView raw_crop;
            if (!crop_eye(source_eye, raw_crop, crop_rect_[0]))
            {
                set_message(tr("The camera image is too small to analyse."));
                advance_lost_state(clock::now());
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                continue;
            }

            if (!calibration_checked_)
            {
                calibration_checked_ = true;
                note_mono_calibration(eye_width_, eye_height_);
            }

            if (calibration_active_)
            {
                intrinsics_[0] = calibrated_intrinsics_[0];
            }
            else
            {
                // Derive pixel focal length from the full uncropped lens diagonal
                // FOV, then project into the centred 4:3 working crop.
                const Intrinsics full = make_intrinsics(eye_fov_deg_, source_eye.width, source_eye.height);
                intrinsics_[0] = make_intrinsics_from_calibration(
                    double(full.pixel_focal_x()), double(full.pixel_focal_y()), 0.5 * double(source_eye.width),
                    0.5 * double(source_eye.height), crop_rect_[0][0], crop_rect_[0][1], crop_rect_[0][2],
                    crop_rect_[0][3]);
            }

            GrayConversion conversion = GrayConversion::Ok;
            if (needs_gray)
            {
                conversion = to_gray(raw_crop, eye_gray_[0]);
                if (conversion == GrayConversion::Ok) eye_views_[0] = view_of(eye_gray_[0]);
            }
            else
                eye_views_[0] = raw_crop;

            if (conversion != GrayConversion::Ok)
            {
                set_message(tr("Frame %1×%2 with %3 channels of %4 bytes: %5.")
                                .arg(frame->width)
                                .arg(frame->height)
                                .arg(frame->channels)
                                .arg(frame->channel_size)
                                .arg(QString::fromLatin1(describe(conversion))));
                advance_lost_state(clock::now());
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                continue;
            }

            update_eye(0, eye_views_[0]);

            if (calibration_active_ && eyes_[0].observation.valid)
            {
                undistort_point(intrinsics_[0], calibrated_distortion_[0][0], calibrated_distortion_[0][1],
                                calibrated_distortion_[0][2], calibrated_distortion_[0][3],
                                calibrated_distortion_[0][4], eyes_[0].observation.center_x,
                                eyes_[0].observation.center_y);
            }

            fused_ok = fuse_eyes(eyes_[0].observation, EyeObservation{}, intrinsics_[0], intrinsics_[0], 0.f, 0.f,
                                 fusion_state_, fused, diagnostics);
        }
        else
        {
            if (!models_loaded_[1])
            {
                QString lazy_error;
                if (!ensure_eye_models(1, stereo_eye_threads_, lazy_error))
                {
                    set_message(lazy_error);
                    advance_lost_state(clock::now());
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    continue;
                }
            }

            layout_ = feed.layout;

            // The setting can be wrong for this camera, in which case the disparity
            // is negative on every frame; the watch below turns the split round for
            // the rest of the run.
            const EyeOrder split_order =
                auto_eye_order_ ? (eye_order_ == EyeOrder::FirstIsLeft ? EyeOrder::FirstIsRight : EyeOrder::FirstIsLeft)
                                : eye_order_;

            // Split and 4:3-crop before grayscale conversion so discarded margins
            // (~17% of a 2560x800 frame) are never converted, and both eyes convert
            // and run neural inference in parallel.
            EyeViews eyes;
            if (!split_composite(composite, layout_, split_order, eyes))
            {
                set_message(tr("The %1 frame %2×%3 cannot be split into two eyes.")
                                .arg(QString::fromLatin1(describe(layout_)))
                                .arg(frame->width)
                                .arg(frame->height));
                advance_lost_state(clock::now());
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                continue;
            }

            eye_width_ = eyes.left.width;
            eye_height_ = eyes.left.height;
            ImageView raw_crops[2];
            if (!crop_eye(eyes.left, raw_crops[0], crop_rect_[0])
                || !crop_eye(eyes.right, raw_crops[1], crop_rect_[1]))
            {
                set_message(tr("An eye image is too small to analyse."));
                advance_lost_state(clock::now());
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                continue;
            }

            if (!calibration_checked_)
            {
                calibration_checked_ = true;
                note_calibration(frame->width, frame->height);
            }

            // One place decides the pixels: the measured ones when a calibration
            // fits, otherwise the ones the field of view setting implies.
            for (int eye = 0; eye < 2; ++eye)
                intrinsics_[eye] = calibration_active_ ? calibrated_intrinsics_[eye]
                                                       : make_intrinsics(eye_fov_deg_, crop_rect_[eye][2],
                                                                         crop_rect_[eye][3]);

            // Cross-eye epipolar smart-zoom hints: when one eye lost its box
            // while the other eye is actively tracking, project the active 3D
            // head estimate into the lost eye to guide a 2x zoomed localizer pass.
            std::optional<BoundingBoxF> epipolar_hint[2];
            if (!eyes_[0].roi && eyes_[1].held.valid && baseline_mm_ > 1.f)
            {
                BoundingBoxF hint;
                if (predict_other_eye_search_roi(eyes_[1].held, intrinsics_[1], intrinsics_[0], baseline_mm_, false,
                                                 hint))
                    epipolar_hint[0] = hint;
            }
            if (!eyes_[1].roi && eyes_[0].held.valid && baseline_mm_ > 1.f)
            {
                BoundingBoxF hint;
                if (predict_other_eye_search_roi(eyes_[0].held, intrinsics_[0], intrinsics_[1], baseline_mm_, true,
                                                 hint))
                    epipolar_hint[1] = hint;
            }

            // Dispatch right eye to helper thread while running left eye here.
            {
                std::lock_guard<std::mutex> lock(right_mutex);
                right_crop_job = raw_crops[1];
                right_epipolar_job = epipolar_hint[1];
                right_needs_gray = needs_gray;
                right_done = false;
                right_start = true;
            }
            right_cv.notify_one();

            GrayConversion left_gray_status = GrayConversion::Ok;
            if (needs_gray)
            {
                left_gray_status = to_gray(raw_crops[0], eye_gray_[0]);
                if (left_gray_status == GrayConversion::Ok) eye_views_[0] = view_of(eye_gray_[0]);
            }
            else
                eye_views_[0] = raw_crops[0];

            if (left_gray_status == GrayConversion::Ok) update_eye(0, eye_views_[0], epipolar_hint[0]);

            GrayConversion right_status = GrayConversion::Ok;
            {
                std::unique_lock<std::mutex> lock(right_mutex);
                right_cv.wait(lock, [&] { return right_done; });
                right_status = right_gray_status;
            }

            const GrayConversion conversion =
                left_gray_status != GrayConversion::Ok ? left_gray_status : right_status;
            if (conversion != GrayConversion::Ok)
            {
                set_message(tr("Frame %1×%2 with %3 channels of %4 bytes: %5.")
                                .arg(frame->width)
                                .arg(frame->height)
                                .arg(frame->channels)
                                .arg(frame->channel_size)
                                .arg(QString::fromLatin1(describe(conversion))));
                advance_lost_state(clock::now());
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                continue;
            }

            // Apply calibrated lens undistortion to both head centres, then remove
            // the right lens' 3D relative rotation before stereo fusion.
            if (calibration_active_)
            {
                for (int eye = 0; eye < 2; ++eye)
                {
                    if (eyes_[eye].observation.valid)
                    {
                        undistort_point(intrinsics_[eye], calibrated_distortion_[eye][0],
                                        calibrated_distortion_[eye][1], calibrated_distortion_[eye][2],
                                        calibrated_distortion_[eye][3], calibrated_distortion_[eye][4],
                                        eyes_[eye].observation.center_x, eyes_[eye].observation.center_y);
                    }
                }
                if (eyes_[1].observation.valid)
                {
                    correct_lens_rotation(calibrated_rotation_[0], calibrated_rotation_[1], calibrated_rotation_[2],
                                          intrinsics_[1], eyes_[1].observation.center_x,
                                          eyes_[1].observation.center_y);
                }
            }

            fused_ok = fuse_eyes(eyes_[0].observation, eyes_[1].observation, intrinsics_[0], intrinsics_[1],
                                 baseline_mm_, stereo_weight_, fusion_state_, fused, diagnostics);
        }

        const auto now = clock::now();
        const double dt = std::chrono::duration<double>(now - last_frame_time).count();
        last_frame_time = now;

        PoseEuler published;
        bool published_now = false;
        if (fused_ok)
        {
            published = publish_pose(fused, float(dt), feed.monocular, diagnostics.rot_uncertainty_deg);
            published_now = true;
        }
        else
            published_now = publish_lost(float(dt), published);
        if (dt > 1e-6)
        {
            const double instant = 1. / dt;
            smoothed_fps = smoothed_fps > 1. ? smoothed_fps * 0.9 + instant * 0.1 : instant;
        }
        smoothed_grab_ms = smoothed_grab_ms > 0. ? smoothed_grab_ms * 0.9 + grab_wait_ms * 0.1 : grab_wait_ms;
        const double processing_ms = std::chrono::duration<double, std::milli>(clock::now() - frame_start).count();

        TrackerStats snapshot;
        {
            QMutexLocker lock(&stats_mutex_);
            stats_.frame_width = frame->width;
            stats_.frame_height = frame->height;
            stats_.channels = frame->channels;
            stats_.stride = frame->stride;
            stats_.channel_size = frame->channel_size;
            stats_.eye_width = eye_views_[0].width;
            stats_.eye_height = eye_views_[0].height;
            stats_.fps = smoothed_fps;
            stats_.processing_ms = processing_ms;
            stats_.grab_wait_ms = smoothed_grab_ms;
            stats_.left_score = eyes_[0].score;
            stats_.right_score = feed.monocular ? 0.f : eyes_[1].score;
            stats_.depth_mm = diagnostics.depth_fused_mm;
            stats_.depth_stereo_mm = diagnostics.depth_stereo_mm;
            stats_.disparity_px = diagnostics.disparity_px;
            stats_.stereo_residual_px = diagnostics.stereo_residual_px;
            stats_.rotation_delta_deg = diagnostics.rotation_delta_deg;
            stats_.stereo_used = diagnostics.stereo_used;
            stats_.monocular_mode = feed.monocular;
            stats_.extracted_left_eye = feed.extract_left_from_composite;
            stats_.eye_order_suspect = !feed.monocular && diagnostics.eye_order_suspect;
            stats_.eye_order_corrected = !feed.monocular && auto_eye_order_;
            stats_.tracking = fused_ok;
            stats_.centered = has_center_reference();
            stats_.afk = afk_.weight() <= 0.f;
            stats_.lost_seconds = afk_.lost_seconds();
            // A held or eased pose is a published pose, so the status line reads
            // what OpenTrack is being sent rather than the pose before the loss.
            if (published_now)
            {
                stats_.tx_cm = published.tx_cm;
                stats_.ty_cm = published.ty_cm;
                stats_.tz_cm = published.tz_cm;
                stats_.yaw_deg = published.yaw_deg;
                stats_.pitch_deg = published.pitch_deg;
                stats_.roll_deg = published.roll_deg;
            }
            // The dialog already says when no head is found; only a diagnosis
            // that is not obvious from the status line belongs here.
            if (fused_ok)
                stats_.message = (!feed.monocular && diagnostics.eye_order_suspect)
                    ? tr("Disparity is negative: the two eye images are swapped. Set Eye order to the other "
                         "half in the tracker settings, then restart tracking.")
                    : QString();
            else
            {
                // "No head" is already in the headline. An inference that failed
                // rather than found nothing is the one thing it cannot show.
                stats_.message = network_error_message(eyes_[0]);
                if (!feed.monocular && stats_.message.isEmpty()) stats_.message = network_error_message(eyes_[1]);
                // The headline says the head is missing; this says what the
                // tracker does about it, which a value alone cannot show.
                if (stats_.message.isEmpty() && stats_.afk)
                    stats_.message = tr("No head for %1 s, so the output is the centre pose. Turn off the "
                                        "idle return to hold the last pose instead.")
                                         .arg(double(stats_.lost_seconds), 0, 'f', 0);
            }
            snapshot = stats_;
        }

        // A negative disparity frame after frame is not a depth: both views see
        // the same head, so the only thing that can turn it negative is which
        // half of the composite is treated as the left eye. Splitting it the
        // other way round fixes the sign and the mirrored lateral position
        // together. Acting here rather than only warning means a swapped camera
        // still tracks correctly the first time; the footer keeps saying it
        // happened, so a wrong guess is never silent.
        if (!feed.monocular && fused_ok && eye_swap_watch_.update(diagnostics.eye_order_suspect))
        {
            auto_eye_order_ = !auto_eye_order_;
            // Every per-eye box was measured in the other image, so the boxes
            // are stale, and a filtered pose built from the mirrored pair would
            // jump when the split changes under it.
            eyes_[0] = {};
            eyes_[1] = {};
            eyes_[1].frames_since_localization = thresholds_.relocalize_frames / 2;
            fusion_state_ = {};
            {
                QMutexLocker lock(&smooth_mutex_);
                filter_.reset();
            }
            afk_.reset();
            reset_center();
            // The halves changed places, so a saved profile describes another
            // feed now; the note is rebuilt against the new order.
            calibration_checked_ = false;
            continue;
        }

        if (stats_log_.is_open())
        {
            stats_log_ << frame->width << 'x' << frame->height << 'x' << frame->channels << " fps " << smoothed_fps
                       << " processing " << processing_ms << " grab " << grab_wait_ms << " L " << eyes_[0].score
                       << " R " << (feed.monocular ? 0.f : eyes_[1].score) << " fused " << (fused_ok ? 1 : 0)
                       << " stereo " << (diagnostics.stereo_used ? 1 : 0) << '\n';
            // Flushed per frame, so a stopped run still has everything on disk.
            stats_log_.flush();
        }

        if (now - last_render > std::chrono::milliseconds(50))
        {
            last_render = now;

            std::shared_ptr<QPointer<QLabel>> target;
            {
                QMutexLocker lock(&preview_mutex_);
                target = preview_target_;
            }
            QCoreApplication* app = QCoreApplication::instance();
            if (target && app)
            {
                const std::shared_ptr<std::atomic_bool> visible = preview_visible_;
                if (!visible->load(std::memory_order_relaxed))
                {
                    // Probe visibility cheaply on the GUI thread without rendering
                    // a preview while the window is hidden or minimized.
                    QMetaObject::invokeMethod(
                        app,
                        [visible, target] {
                            QLabel* label = target->data();
                            if (label && label->isVisible())
                                visible->store(true, std::memory_order_relaxed);
                        },
                        Qt::QueuedConnection);
                }
                else
                {
                    QImage panel;
                    if (snapshot.monocular_mode)
                    {
                        const QString info =
                            tr("%1×%2 · %3 fps · %4 ms · score %5 · %6 mm · %7")
                                .arg(snapshot.frame_width)
                                .arg(snapshot.frame_height)
                                .arg(snapshot.fps, 0, 'f', 0)
                                .arg(snapshot.processing_ms, 0, 'f', 1)
                                .arg(double(snapshot.left_score), 0, 'f', 2)
                                .arg(snapshot.depth_mm, 0, 'f', 0)
                                .arg(snapshot.extracted_left_eye ? tr("mono (left SBS)") : tr("mono"));
                        panel = render_preview_mono(eyes_[0], info);
                    }
                    else
                    {
                        const QString info = tr("%1×%2 · %3 fps · %4 ms · L %5 R %6 · %7 mm · %8%9")
                                                 .arg(snapshot.frame_width)
                                                 .arg(snapshot.frame_height)
                                                 .arg(snapshot.fps, 0, 'f', 0)
                                                 .arg(snapshot.processing_ms, 0, 'f', 1)
                                                 .arg(double(snapshot.left_score), 0, 'f', 2)
                                                 .arg(double(snapshot.right_score), 0, 'f', 2)
                                                 .arg(snapshot.depth_mm, 0, 'f', 0)
                                                 .arg(snapshot.stereo_used ? tr("stereo") : tr("mono"))
                                                 .arg(snapshot.eye_order_corrected ? tr(" · swapped") : QString());
                        panel = render_preview(eyes_[0], eyes_[1], info);
                    }
                    QMetaObject::invokeMethod(
                        app,
                        [visible, target, panel] {
                            QLabel* label = target->data();
                            if (!label) return;
                            if (!label->isVisible())
                            {
                                visible->store(false, std::memory_order_relaxed);
                                return;
                            }
                            const QSize size = label->size().isEmpty() ? panel.size() : label->size();
                            label->setPixmap(QPixmap::fromImage(panel).scaled(size, Qt::KeepAspectRatio,
                                                                              Qt::FastTransformation));
                        },
                        Qt::QueuedConnection);
                }
            }
        }
    }
}

QImage Tracker::render_preview_mono(const EyeTrack& eye, const QString& info)
{
    constexpr int footer = 20;
    const int preview_factor = std::max(1, eye_views_[0].width / 500);
    decimate_area(eye_views_[0], preview_[0], preview_factor);

    if (preview_[0].empty())
    {
        QImage canvas(480, 96, QImage::Format_RGB32);
        canvas.fill(Qt::black);
        QPainter painter(&canvas);
        painter.setPen(Qt::white);
        painter.drawText(canvas.rect().adjusted(8, 8, -8, -8), Qt::AlignLeft | Qt::AlignTop | Qt::TextWordWrap,
                         info);
        return canvas;
    }

    const int w = preview_[0].width;
    const int h = preview_[0].height;
    QImage canvas(w, h + footer, QImage::Format_RGB32);
    canvas.fill(Qt::black);

    QPainter painter(&canvas);
    const QImage view(preview_[0].pixels.data(), w, h, w, QImage::Format_Grayscale8);
    painter.drawImage(0, 0, view);

    const float scale_x = float(w) / float(eye_views_[0].width);
    const float scale_y = float(h) / float(eye_views_[0].height);

    if (eye.observation.valid && !eye.observation.box.empty())
    {
        painter.setPen(QPen(QColor(80, 255, 120), 2));
        painter.drawRect(QRectF(eye.observation.box.x * scale_x, eye.observation.box.y * scale_y,
                                eye.observation.box.width * scale_x, eye.observation.box.height * scale_y));
    }
    else if (eye.roi)
    {
        painter.setPen(QPen(QColor(160, 160, 160), 1, Qt::DashLine));
        painter.drawRect(QRectF(eye.roi->x * scale_x, eye.roi->y * scale_y, eye.roi->width * scale_x,
                                eye.roi->height * scale_y));
    }

    if (eye.localizer_roi)
    {
        painter.setPen(QPen(QColor(255, 210, 60), 1));
        painter.drawRect(QRectF(eye.localizer_roi->x * scale_x, eye.localizer_roi->y * scale_y,
                                eye.localizer_roi->width * scale_x, eye.localizer_roi->height * scale_y));
    }

    painter.setPen(Qt::white);
    painter.drawText(QRect(6, h + 2, canvas.width() - 12, footer - 2), Qt::AlignLeft | Qt::AlignVCenter, info);
    return canvas;
}

QImage Tracker::render_preview(const EyeTrack& left, const EyeTrack& right, const QString& info)
{
    constexpr int footer = 20;
    // The preview is a thumbnail: sampling every fourth pixel is what a panel
    // refreshed twenty times a second can afford on a full resolution crop.
    const int preview_factor = std::clamp(eye_views_[0].width / 266, 1, 4);
    decimate_area(eye_views_[0], preview_[0], preview_factor);
    decimate_area(eye_views_[1], preview_[1], preview_factor);

    if (preview_[0].empty() || preview_[1].empty())
    {
        QImage canvas(640, 96, QImage::Format_RGB32);
        canvas.fill(Qt::black);
        QPainter painter(&canvas);
        painter.setPen(Qt::white);
        painter.drawText(canvas.rect().adjusted(8, 8, -8, -8), Qt::AlignLeft | Qt::AlignTop | Qt::TextWordWrap,
                         info);
        return canvas;
    }

    const int image_width = preview_[0].width;
    const int image_height = std::max(preview_[0].height, preview_[1].height);
    QImage canvas(image_width * 2, image_height + footer, QImage::Format_RGB32);
    canvas.fill(Qt::black);

    QPainter painter(&canvas);

    // Boxes live in working pixels, the thumbnail does not.
    auto draw_eye = [&painter, image_height](const GrayImage& image, const ImageView& working, const EyeTrack& eye,
                                             int offset_x, const QString& label) {
        const QImage view(image.pixels.data(), image.width, image.height, image.width, QImage::Format_Grayscale8);
        painter.drawImage(offset_x, 0, view);

        const float scale_x = float(image.width) / float(working.width);
        const float scale_y = float(image.height) / float(working.height);

        if (eye.observation.valid && !eye.observation.box.empty())
        {
            painter.setPen(QPen(QColor(80, 255, 120), 2));
            painter.drawRect(QRectF(offset_x + eye.observation.box.x * scale_x,
                                    eye.observation.box.y * scale_y, eye.observation.box.width * scale_x,
                                    eye.observation.box.height * scale_y));
        }
        else if (eye.roi)
        {
            painter.setPen(QPen(QColor(160, 160, 160), 1, Qt::DashLine));
            painter.drawRect(QRectF(offset_x + eye.roi->x * scale_x, eye.roi->y * scale_y,
                                    eye.roi->width * scale_x, eye.roi->height * scale_y));
        }

        if (eye.localizer_roi)
        {
            painter.setPen(QPen(QColor(255, 210, 60), 1));
            painter.drawRect(QRectF(offset_x + eye.localizer_roi->x * scale_x,
                                    eye.localizer_roi->y * scale_y, eye.localizer_roi->width * scale_x,
                                    eye.localizer_roi->height * scale_y));
        }

        painter.setPen(Qt::white);
        painter.drawText(offset_x + 6, image_height - 8, label);

        painter.setPen(QPen(QColor(80, 160, 255), 2));
        painter.drawLine(offset_x, 0, offset_x, image_height);
    };

    const QString left_label = tr("L  score %1").arg(double(left.score), 0, 'f', 2);
    const QString right_label = tr("R  score %1").arg(double(right.score), 0, 'f', 2);
    draw_eye(preview_[0], eye_views_[0], left, 0, left_label);
    draw_eye(preview_[1], eye_views_[1], right, image_width, right_label);

    painter.setPen(Qt::white);
    painter.drawText(QRect(6, image_height + 2, canvas.width() - 12, footer - 2),
                     Qt::AlignLeft | Qt::AlignVCenter, info);
    return canvas;
}

void Tracker::data(double* data)
{
    if (!data) return;
    QMutexLocker lock(&pose_mutex_);
    for (int i = 0; i < 6; ++i) data[i] = pose_[i];
}

bool Tracker::center()
{
    // Returning true tells OpenTrack the plugin centres itself, so its own
    // per-axis zeroing and Euler-angle centering must not run on top of ours.
    // The capture happens on the next fused frame, see publish_pose().
    center_requested_ = true;
    return true;
}

bool Tracker::has_center_reference() const
{
    QMutexLocker lock(&center_mutex_);
    return center_.valid;
}

void Tracker::reset_center()
{
    center_requested_ = false;
    QMutexLocker lock(&center_mutex_);
    center_ = {};
}

TrackerStats Tracker::stats() const
{
    QMutexLocker lock(&stats_mutex_);
    return stats_;
}

void Tracker::stop()
{
    stopping_ = true;
    if (worker_thread_)
    {
        worker_thread_->wait();
        worker_thread_.reset();
    }
    camera_.stop();
    const int sw = seen_width_.load(std::memory_order_relaxed);
    const int sh = seen_height_.load(std::memory_order_relaxed);
    if (sw > 0 && sh > 0
        && (QString(settings_.detected_camera) != last_camera_name_ || int(settings_.detected_width) != sw
            || int(settings_.detected_height) != sh))
    {
        settings_.detected_camera = last_camera_name_;
        settings_.detected_width = sw;
        settings_.detected_height = sh;
        if (auto_capture_) settings_.b->save();
    }
    if (stats_log_.is_open())
    {
        stats_log_.flush();
        stats_log_.close();
    }
    eyes_[0] = {};
    eyes_[1] = {};
    reset_center();
    afk_.reset();

    calibration_checked_ = false;
    calibration_active_ = false;

    // A stopped tracker is not following anything, and the last frame's stats
    // must not keep saying it is: the calibration wizard reads this to tell its
    // own camera from a feed OpenTrack still has running.
    {
        QMutexLocker lock(&stats_mutex_);
        stats_.tracking = false;
        stats_.message.clear();
    }

    // The worker is gone, so nothing can be posted against a dying label.
    {
        QMutexLocker lock(&preview_mutex_);
        preview_target_.reset();
    }

    // Keep the single preview widget for the next run but drop the stale image,
    // so a stopped tracker does not keep showing the last frame.
    if (QLabel* label = preview_label_.data(); label && label->thread() == QThread::currentThread())
    {
        label->setPixmap(QPixmap());
        label->setText(tr("PS4 stereo camera stopped."));
    }
}

} // namespace ps4_stereo

OPENTRACK_DECLARE_TRACKER(ps4_stereo::Tracker,
                          ps4_stereo::TrackerDialog,
                          ps4_stereo::PluginMetadata)
