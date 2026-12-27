#pragma once

#include "tracker/ps4_stereo_tracker.hpp"

#include <QDialog>

#include <chrono>
#include <memory>
#include <vector>

class QCheckBox;
class QFrame;
class QLabel;
class QProgressBar;
class QPushButton;

namespace ps4_stereo
{

// Quick, tape-free calibration wizard for the PS4 Stereo Camera.
//
// Because the PS4 Camera's focal lengths, lens spacing (79.5 mm), and diagonal
// FOV (83.2 deg) are baked into the tracker, the user does not need a tape
// measure. A single 5-second stillness capture verifies stereo health and eye
// order, measures rest jitter, and computes the lightest smoothing that keeps
// the view steady.
class CalibrationWizard final : public QDialog
{
public:
    CalibrationWizard(Tracker* tracker, Settings& settings, QWidget* parent = nullptr);
    ~CalibrationWizard() override { stop_feed(); }

private:
    void build_ui();
    void tick();
    void refresh_ui();
    void start_calibration();
    void finish_calibration();
    void apply();
    void reject() override;

    void start_feed();
    void stop_feed();

    Tracker* active_tracker();
    const TrackerStats* snapshot();

    static double spread(const std::vector<double>& values);

    Tracker* tracker_ = nullptr;
    Settings& settings_;

    TrackerStats current_;
    bool have_current_ = false;

    bool collecting_ = false;
    std::chrono::steady_clock::time_point start_time_;
    std::chrono::steady_clock::time_point deadline_;

    std::vector<double> rest_x_, rest_y_, rest_yaw_;
    std::vector<double> depth_samples_, residual_samples_;
    int stereo_frames_ = 0;
    int mono_frames_ = 0;
    int swapped_frames_ = 0;
    int total_frames_ = 0;

    bool calibrated_ = false;
    bool smoothing_ready_ = false;
    double rest_jitter_mm_ = 0.;
    double rest_jitter_deg_ = 0.;
    double smoothing_proposal_ = 0.;
    double avg_depth_mm_ = 0.;
    double avg_residual_px_ = 0.;
    bool propose_flip_eye_order_ = false;

    std::unique_ptr<Tracker> own_tracker_;
    QString feed_error_;

    QFrame* feed_frame_ = nullptr;
    QLabel* live_badge_ = nullptr;
    QPushButton* calibrate_btn_ = nullptr;
    QProgressBar* progress_bar_ = nullptr;
    QLabel* result_label_ = nullptr;
    QCheckBox* apply_smoothing_ = nullptr;
    QCheckBox* apply_ps4_defaults_ = nullptr;
    QPushButton* apply_btn_ = nullptr;
};

} // namespace ps4_stereo
