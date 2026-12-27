#pragma once

#include "api/plugin-api.hpp"
#include "tracker/ps4_stereo_settings.hpp"

#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QLabel>
#include <QPushButton>
#include <QSlider>
#include <QSpinBox>
#include <QVBoxLayout>

namespace ps4_stereo
{

class Tracker;
struct TrackerStats;

class TrackerDialog final : public ITrackerDialog
{
public:
    TrackerDialog();
    void register_tracker(ITracker*) override;
    void unregister_tracker() override;
    void save() override;
    void reload() override;
    bool embeddable() noexcept override;

private:
    void build_ui();
    void poll_status();
    void update_calibration_summary();
    void reload_cameras();
    void update_mode_fields();
    void set_smoothing_display(double value);

    Settings settings_;
    Tracker* tracker_ = nullptr;

    QComboBox* camera_ = nullptr;
    QPushButton* camera_refresh_ = nullptr;
    QComboBox* input_mode_ = nullptr;
    QCheckBox* auto_mode_ = nullptr;
    QSpinBox* request_width_ = nullptr;
    QSpinBox* request_height_ = nullptr;
    QSpinBox* request_fps_ = nullptr;
    QComboBox* layout_ = nullptr;
    QComboBox* eye_order_ = nullptr;
    QLabel* feed_value_ = nullptr;

    QComboBox* pose_model_ = nullptr;
    QSpinBox* num_threads_ = nullptr;
    QDoubleSpinBox* min_score_ = nullptr;

    QDoubleSpinBox* fov_ = nullptr;
    QDoubleSpinBox* baseline_ = nullptr;
    QDoubleSpinBox* stereo_weight_ = nullptr;

    QDoubleSpinBox* offset_fwd_ = nullptr;
    QDoubleSpinBox* offset_up_ = nullptr;
    QDoubleSpinBox* offset_right_ = nullptr;
    QCheckBox* afk_enabled_ = nullptr;
    QDoubleSpinBox* afk_after_ = nullptr;
    QSlider* smoothing_ = nullptr;
    QLabel* smoothing_value_ = nullptr;
    QLabel* calibration_summary_ = nullptr;

    QLabel* status_headline_ = nullptr;
    QLabel* status_details_ = nullptr;
    QLabel* status_message_ = nullptr;

};

class PluginMetadata final : public Metadata
{
public:
    QString name() override { return tr("PS4 Stereo NeuralNet"); }
    QIcon icon() override
    {
        QIcon ico;
        ico.addFile(QStringLiteral(":/ps4-stereo/icon-16.png"));
        ico.addFile(QStringLiteral(":/ps4-stereo/icon-20.png"));
        ico.addFile(QStringLiteral(":/ps4-stereo/icon-24.png"));
        ico.addFile(QStringLiteral(":/ps4-stereo/icon-32.png"));
        ico.addFile(QStringLiteral(":/ps4-stereo/icon-48.png"));
        ico.addFile(QStringLiteral(":/ps4-stereo/icon-64.png"));
        ico.addFile(QStringLiteral(":/ps4-stereo/icon-256.png"));
        return ico;
    }
};

} // namespace ps4_stereo
