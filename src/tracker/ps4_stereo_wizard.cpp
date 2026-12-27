#include "tracker/ps4_stereo_wizard.hpp"

#include "pose/pose_math.hpp"

#include <QCheckBox>
#include <QFrame>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QProgressBar>
#include <QPushButton>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <numeric>

namespace ps4_stereo
{
namespace
{

constexpr double sample_seconds = 5.0;
constexpr double target_rest_jitter_mm = 0.5;
constexpr double smoothing_min = 0.15;
constexpr double smoothing_max = 0.90;
constexpr float nominal_dt_s = 1.f / 60.f;
constexpr std::size_t minimum_samples = 20;

// Measured PS4 Stereo Camera factory defaults (ps4_measurements.md).
constexpr double ps4_default_fov_deg = 83.2;
constexpr double ps4_default_baseline_mm = 79.5;

double mean_of(const std::vector<double>& values)
{
    if (values.empty()) return 0.;
    return std::accumulate(values.begin(), values.end(), 0.) / double(values.size());
}

} // namespace

CalibrationWizard::CalibrationWizard(Tracker* tracker, Settings& settings, QWidget* parent)
    : QDialog(parent)
    , tracker_(tracker)
    , settings_(settings)
{
    setWindowTitle(tr("Quick Calibration — PS4 Stereo"));
    setModal(true);

    build_ui();

    auto* timer = new QTimer(this);
    connect(timer, &QTimer::timeout, this, [this] { tick(); });
    timer->setInterval(50);
    timer->start();

    tick();

    // Open the camera after the dialog appears so startup never freezes the UI.
    QTimer::singleShot(0, this, [this] { start_feed(); });
}

void CalibrationWizard::reject()
{
    stop_feed();
    QDialog::reject();
}

void CalibrationWizard::start_feed()
{
    if (own_tracker_) return;

    // If OpenTrack is already tracking, reuse its live stats directly instead of
    // opening a second handle to the same camera.
    if (snapshot() && (current_.frame_width > 0 || current_.tracking))
    {
        feed_error_.clear();
        refresh_ui();
        return;
    }

    own_tracker_ = std::make_unique<Tracker>();
    feed_error_.clear();

    const module_status status = own_tracker_->start_tracker(feed_frame_);
    if (!status.is_ok())
    {
        own_tracker_.reset();
        feed_error_ = status.error;
    }

    refresh_ui();
}

void CalibrationWizard::stop_feed()
{
    if (!own_tracker_) return;
    own_tracker_->stop();
    own_tracker_.reset();
}

void CalibrationWizard::build_ui()
{
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(14, 14, 14, 14);
    root->setSpacing(10);

    auto* intro = new QLabel(
        tr("<b>Quick Calibration (No Tape Measure Needed)</b><br>"
           "PS4 Stereo Camera geometry (79.5 mm baseline, 83.2° diagonal FOV) is built in. "
           "Sit in your normal position, look at the screen, and press <b>Calibrate</b> to check "
           "stereo alignment and automatically tune smoothing for your lighting."),
        this);
    intro->setWordWrap(true);
    root->addWidget(intro);

    // Live camera preview
    feed_frame_ = new QFrame(this);
    feed_frame_->setMinimumHeight(210);
    feed_frame_->setFrameShape(QFrame::StyledPanel);
    feed_frame_->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    root->addWidget(feed_frame_, 1);

    live_badge_ = new QLabel(tr("Starting camera…"), this);
    live_badge_->setWordWrap(true);
    root->addWidget(live_badge_);

    // Action & progress
    auto* action_row = new QHBoxLayout;
    calibrate_btn_ = new QPushButton(tr("Run Quick Calibration (5 s)"), this);
    calibrate_btn_->setAutoDefault(false);
    calibrate_btn_->setMinimumHeight(32);

    progress_bar_ = new QProgressBar(this);
    progress_bar_->setRange(0, 100);
    progress_bar_->setValue(0);
    progress_bar_->setVisible(false);

    action_row->addWidget(calibrate_btn_);
    action_row->addWidget(progress_bar_, 1);
    root->addLayout(action_row);

    // Results box
    auto* results_group = new QGroupBox(tr("Calibration Results"), this);
    auto* results_layout = new QVBoxLayout(results_group);
    results_layout->setSpacing(6);

    result_label_ = new QLabel(tr("Press <b>Run Quick Calibration</b> and hold your head still for 5 seconds."),
                               results_group);
    result_label_->setWordWrap(true);
    results_layout->addWidget(result_label_);

    apply_smoothing_ = new QCheckBox(tr("Apply recommended smoothing"), results_group);
    apply_smoothing_->setChecked(false);
    apply_smoothing_->setEnabled(false);
    results_layout->addWidget(apply_smoothing_);

    const bool ps4_cam = is_ps4_camera_name(settings_.camera_name);
    const bool stale_geometry = ps4_cam
        && (std::fabs(double(settings_.eye_fov_deg) - ps4_default_fov_deg) > 1.0
            || std::fabs(double(settings_.baseline_mm) - ps4_default_baseline_mm) > 1.0);
    apply_ps4_defaults_ = new QCheckBox(
        tr("Use built-in PS4 Camera geometry (83.2° FOV, 79.5 mm baseline)"), results_group);
    apply_ps4_defaults_->setChecked(stale_geometry);
    apply_ps4_defaults_->setVisible(ps4_cam);
    results_layout->addWidget(apply_ps4_defaults_);

    root->addWidget(results_group);

    // Footer buttons
    auto* buttons = new QHBoxLayout;
    auto* cancel_btn = new QPushButton(tr("Cancel"), this);
    cancel_btn->setAutoDefault(false);
    apply_btn_ = new QPushButton(tr("Apply && Close"), this);
    apply_btn_->setDefault(true);
    apply_btn_->setEnabled(stale_geometry);

    buttons->addWidget(cancel_btn);
    buttons->addStretch(1);
    buttons->addWidget(apply_btn_);
    root->addLayout(buttons);

    connect(calibrate_btn_, &QPushButton::clicked, this, [this] { start_calibration(); });
    connect(apply_btn_, &QPushButton::clicked, this, [this] { apply(); });
    connect(cancel_btn, &QPushButton::clicked, this, [this] { reject(); });
    connect(apply_smoothing_, &QCheckBox::toggled, this, [this](bool) { refresh_ui(); });
    connect(apply_ps4_defaults_, &QCheckBox::toggled, this, [this](bool) { refresh_ui(); });

    setMinimumWidth(560);
    resize(600, 560);
    refresh_ui();
}

Tracker* CalibrationWizard::active_tracker()
{
    if (own_tracker_) return own_tracker_.get();
    if (tracker_ && !Tracker::alive(tracker_)) tracker_ = nullptr;
    return tracker_;
}

const TrackerStats* CalibrationWizard::snapshot()
{
    Tracker* tracker = active_tracker();
    if (!tracker)
    {
        have_current_ = false;
        return nullptr;
    }
    current_ = tracker->stats();
    have_current_ = true;
    return &current_;
}

double CalibrationWizard::spread(const std::vector<double>& values)
{
    if (values.size() < minimum_samples) return 0.;
    const double mean = mean_of(values);
    double squares = 0.;
    for (const double value : values)
    {
        const double offset = value - mean;
        squares += offset * offset;
    }
    return std::sqrt(squares / double(values.size() - 1));
}

void CalibrationWizard::start_calibration()
{
    collecting_ = true;
    calibrated_ = false;
    smoothing_ready_ = false;
    propose_flip_eye_order_ = false;

    rest_x_.clear();
    rest_y_.clear();
    rest_yaw_.clear();
    depth_samples_.clear();
    residual_samples_.clear();
    stereo_frames_ = 0;
    mono_frames_ = 0;
    swapped_frames_ = 0;
    total_frames_ = 0;

    start_time_ = std::chrono::steady_clock::now();
    deadline_ = start_time_ + std::chrono::milliseconds(qint64(sample_seconds * 1000.));

    progress_bar_->setValue(0);
    progress_bar_->setVisible(true);
    result_label_->setText(tr("Hold still and look naturally at the screen…"));
    apply_smoothing_->setChecked(false);
    apply_smoothing_->setEnabled(false);

    refresh_ui();
}

void CalibrationWizard::finish_calibration()
{
    collecting_ = false;
    progress_bar_->setVisible(false);

    if (rest_x_.size() < minimum_samples)
    {
        result_label_->setText(
            tr("Too few tracked frames (%1). Make sure your face is clearly visible in the camera and try again.")
                .arg(rest_x_.size()));
        refresh_ui();
        return;
    }

    const double dx = spread(rest_x_);
    const double dy = spread(rest_y_);
    rest_jitter_mm_ = std::sqrt(dx * dx + dy * dy) * 10.; // cm to mm
    rest_jitter_deg_ = spread(rest_yaw_);
    avg_depth_mm_ = mean_of(depth_samples_);
    avg_residual_px_ = mean_of(residual_samples_);
    propose_flip_eye_order_ = swapped_frames_ > (total_frames_ / 2);
    calibrated_ = true;

    float proposal = 0.f;
    if (smoothing_for_jitter(float(rest_jitter_mm_), float(double(settings_.smoothing)),
                             float(target_rest_jitter_mm), nominal_dt_s, proposal))
    {
        smoothing_proposal_ = std::clamp(double(proposal), smoothing_min, smoothing_max);
        smoothing_ready_ = true;
        apply_smoothing_->setText(
            tr("Apply recommended smoothing (%1 %)").arg(int(std::lround(smoothing_proposal_ * 100.))));
        apply_smoothing_->setEnabled(true);
        apply_smoothing_->setChecked(true);
    }

    const bool ran_monocular = mono_frames_ > (total_frames_ / 2);
    const bool stereo_healthy = stereo_frames_ >= (total_frames_ / 2);
    QString summary = tr("<b>Rest jitter:</b> %1 mm · %2°")
                          .arg(rest_jitter_mm_, 0, 'f', 2)
                          .arg(rest_jitter_deg_, 0, 'f', 2);

    if (avg_depth_mm_ > 100.)
    {
        if (ran_monocular)
        {
            summary += tr("<br><b>Seated distance:</b> ~%1 cm · monocular mode")
                           .arg(avg_depth_mm_ * 0.1, 0, 'f', 0);
        }
        else
        {
            summary += tr("<br><b>Seated distance:</b> ~%1 cm · %2 (residual %3 px)")
                           .arg(avg_depth_mm_ * 0.1, 0, 'f', 0)
                           .arg(stereo_healthy ? tr("stereo active") : tr("monocular fallback"))
                           .arg(avg_residual_px_, 0, 'f', 1);
        }
    }
    if (!ran_monocular && propose_flip_eye_order_)
        summary += tr("<br><b>Eye order:</b> auto-corrected; will save the fixed order.");

    result_label_->setText(summary);
    refresh_ui();
}

void CalibrationWizard::tick()
{
    const TrackerStats* s = snapshot();

    if (!feed_error_.isEmpty())
    {
        live_badge_->setText(QStringLiteral("<b style=\"color:#d9534f;\">%1</b>").arg(feed_error_));
    }
    else if (!s || s->frame_width <= 0)
    {
        live_badge_->setText(tr("Waiting for camera frames…"));
    }
    else if (!s->tracking)
    {
        live_badge_->setText(
            QStringLiteral("<b style=\"color:#d6a419;\">● %1</b> · %2×%3 · %4 fps")
                .arg(tr("Waiting for a head"))
                .arg(s->frame_width)
                .arg(s->frame_height)
                .arg(s->fps, 0, 'f', 0));
    }
    else
    {
        live_badge_->setText(
            QStringLiteral("<b style=\"color:#3fae5a;\">● %1</b> · ~%2 cm · %3 · %4 fps · %5 ms")
                .arg(tr("Head tracked"))
                .arg(double(s->depth_mm) * 0.1, 0, 'f', 0)
                .arg(s->stereo_used ? tr("stereo") : tr("mono"))
                .arg(s->fps, 0, 'f', 0)
                .arg(s->processing_ms, 0, 'f', 1));
    }

    if (collecting_)
    {
        const auto now = std::chrono::steady_clock::now();
        if (s && s->tracking)
        {
            ++total_frames_;
            rest_x_.push_back(s->tx_cm);
            rest_y_.push_back(s->ty_cm);
            rest_yaw_.push_back(s->yaw_deg);
            if (s->depth_mm > 100.f) depth_samples_.push_back(double(s->depth_mm));
            if (s->monocular_mode) ++mono_frames_;
            if (s->stereo_used)
            {
                ++stereo_frames_;
                residual_samples_.push_back(double(s->stereo_residual_px));
            }
            if (s->eye_order_corrected) ++swapped_frames_;
        }

        const double elapsed = std::chrono::duration<double>(now - start_time_).count();
        progress_bar_->setValue(std::clamp(int(std::lround(elapsed / sample_seconds * 100.)), 0, 100));

        if (now >= deadline_)
            finish_calibration();
    }

    refresh_ui();
}

void CalibrationWizard::refresh_ui()
{
    const bool ready = have_current_ && current_.tracking;
    calibrate_btn_->setEnabled(!collecting_ && ready);
    calibrate_btn_->setText(collecting_ ? tr("Measuring… hold still") : tr("Run Quick Calibration (5 s)"));

    const bool anything_to_apply = (smoothing_ready_ && apply_smoothing_->isChecked())
        || apply_ps4_defaults_->isChecked()
        || propose_flip_eye_order_;
    apply_btn_->setEnabled(!collecting_ && anything_to_apply);
}

void CalibrationWizard::apply()
{
    if (smoothing_ready_ && apply_smoothing_->isChecked())
        settings_.smoothing = smoothing_proposal_;

    if (apply_ps4_defaults_->isChecked())
    {
        settings_.eye_fov_deg = ps4_default_fov_deg;
        settings_.baseline_mm = ps4_default_baseline_mm;
        settings_.eye_order = EyeOrder::FirstIsRight;
    }
    else if (propose_flip_eye_order_)
    {
        const EyeOrder current = settings_.eye_order;
        settings_.eye_order = current == EyeOrder::FirstIsLeft ? EyeOrder::FirstIsRight : EyeOrder::FirstIsLeft;
    }

    settings_.b->save();
    stop_feed();
    accept();
}

} // namespace ps4_stereo
