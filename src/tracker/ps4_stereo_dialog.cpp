#include "tracker/ps4_stereo_dialog.hpp"

#include "camera/camera_capture.hpp"
#include "options/tie.hpp"
#include "tracker/ps4_stereo_wizard.hpp"
#include "tracker/ps4_stereo_tracker.hpp"
#include "video/camera.hpp"

#include <QDir>
#include <QFont>
#include <QFontDatabase>
#include <QFormLayout>
#include <QFrame>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QTabWidget>
#include <QTimer>

#include <algorithm>
#include <cmath>

namespace ps4_stereo
{
namespace
{

QDoubleSpinBox* make_double(QWidget* parent, double minimum, double maximum, int decimals, double step,
                           const QString& suffix)
{
    auto* box = new QDoubleSpinBox(parent);
    box->setRange(minimum, maximum);
    box->setDecimals(decimals);
    box->setSingleStep(step);
    box->setSuffix(suffix);
    box->setKeyboardTracking(false);
    box->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    return box;
}

QDoubleSpinBox* make_percent(QWidget* parent)
{
    return make_double(parent, 0., 100., 0, 1., QStringLiteral(" %"));
}

QSpinBox* make_int(QWidget* parent, int minimum, int maximum, int step, const QString& suffix = QString())
{
    auto* box = new QSpinBox(parent);
    box->setRange(minimum, maximum);
    box->setSingleStep(step);
    if (!suffix.isEmpty()) box->setSuffix(suffix);
    box->setKeyboardTracking(false);
    box->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    return box;
}

QFormLayout* form_for(QGroupBox* group)
{
    auto* form = new QFormLayout(group);
    form->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
    form->setLabelAlignment(Qt::AlignLeft | Qt::AlignVCenter);
    form->setHorizontalSpacing(12);
    form->setVerticalSpacing(6);
    return form;
}

QHBoxLayout* row_layout()
{
    auto* row = new QHBoxLayout;
    row->setContentsMargins(0, 0, 0, 0);
    row->setSpacing(6);
    return row;
}

QWidget* wrap(QWidget* parent, QLayout* layout)
{
    auto* widget = new QWidget(parent);
    widget->setLayout(layout);
    return widget;
}

} // namespace

TrackerDialog::TrackerDialog()
{
    setWindowTitle(tr("PS4 Stereo NeuralNet"));
    build_ui();

    auto* timer = new QTimer(this);
    connect(timer, &QTimer::timeout, this, [this] { poll_status(); });
    timer->setInterval(250);
    timer->start();

    poll_status();
}

void TrackerDialog::build_ui()
{
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(0, 0, 0, 0);

    // The options page is shorter than this many settings need, and a group box
    // per concern is worth more than fitting on one screen.
    auto* scroll = new QScrollArea(this);
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);

    auto* page = new QWidget(scroll);
    auto* page_layout = new QVBoxLayout(page);
    page_layout->setContentsMargins(8, 8, 8, 8);
    page_layout->setSpacing(10);
    scroll->setWidget(page);

    root->addWidget(scroll);

    auto* tabs = new QTabWidget(page);
    page_layout->addWidget(tabs);

    auto* setup_page = new QWidget(tabs);
    auto* setup_layout = new QVBoxLayout(setup_page);
    setup_layout->setContentsMargins(6, 8, 6, 8);
    setup_layout->setSpacing(10);

    auto* advanced_page = new QWidget(tabs);
    auto* advanced_layout = new QVBoxLayout(advanced_page);
    advanced_layout->setContentsMargins(6, 8, 6, 8);
    advanced_layout->setSpacing(10);

    const QFont mono = QFontDatabase::systemFont(QFontDatabase::FixedFont);

    // Setup: camera selection and live feed.
    auto* camera_group = new QGroupBox(tr("Camera"), setup_page);
    auto* camera_form = form_for(camera_group);

    camera_ = new QComboBox(camera_group);
    camera_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    camera_->setMinimumContentsLength(26);
    for (const QString& name : video::camera_names())
        camera_->addItem(name);

    camera_refresh_ = new QPushButton(tr("Refresh"), camera_group);
    camera_refresh_->setAutoDefault(false);
    camera_refresh_->setToolTip(tr("Look for cameras again. Devices connected after this page was opened are "
                                   "not listed until the list is rebuilt."));

    auto* camera_row = row_layout();
    camera_row->addWidget(camera_, 1);
    camera_row->addWidget(camera_refresh_);
    camera_form->addRow(tr("Camera"), wrap(camera_group, camera_row));

    input_mode_ = new QComboBox(camera_group);
    input_mode_->addItem(tr("Auto (Stereo SBS / Single Camera)"), int(InputMode::Auto));
    input_mode_->addItem(tr("Stereo (Dual-Eye)"), int(InputMode::Stereo));
    input_mode_->addItem(tr("Monocular (Single / Left Eye)"), int(InputMode::Monocular));
    input_mode_->setToolTip(
        tr("Auto tracks side-by-side stereo feeds in dual-eye mode and switches automatically to monocular mode "
           "for single-lens PS4 feeds or any regular webcam. Monocular also lets you track the left eye from an "
           "SBS feed at half CPU cost without changing PSCam4Win."));
    camera_form->addRow(tr("Input mode"), input_mode_);

    feed_value_ = new QLabel(tr("Start tracking to read the feed."), camera_group);
    feed_value_->setWordWrap(true);
    camera_form->addRow(tr("Live feed"), feed_value_);

    auto* tracking_group = new QGroupBox(tr("Tracking"), setup_page);
    auto* tracking_form = form_for(tracking_group);

    smoothing_ = new QSlider(Qt::Horizontal, tracking_group);
    smoothing_->setRange(0, 95);
    smoothing_->setSingleStep(1);
    smoothing_->setPageStep(5);
    smoothing_->setToolTip(tr("Reduces small jitter at rest while staying responsive when you move."));

    smoothing_value_ = new QLabel(tracking_group);
    smoothing_value_->setMinimumWidth(96);
    smoothing_value_->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    auto* smoothing_row = row_layout();
    smoothing_row->addWidget(smoothing_, 1);
    smoothing_row->addWidget(smoothing_value_);
    tracking_form->addRow(tr("Smoothing"), wrap(tracking_group, smoothing_row));

    afk_enabled_ = new QCheckBox(tr("Return to centre when away"), tracking_group);
    afk_enabled_->setToolTip(tr("Ease the view back to centre after your head leaves the frame."));
    afk_after_ = make_double(tracking_group, 1., 60., 0, 1., QStringLiteral(" s"));
    afk_after_->setToolTip(tr("Seconds before returning to centre."));
    auto* afk_row = row_layout();
    afk_row->addWidget(afk_enabled_);
    afk_row->addStretch(1);
    afk_row->addWidget(new QLabel(tr("after"), tracking_group));
    afk_row->addWidget(afk_after_);
    tracking_form->addRow(tr("Head lost"), wrap(tracking_group, afk_row));

    auto* wizard_button = new QPushButton(tr("Quick Calibration…"), tracking_group);
    wizard_button->setAutoDefault(false);
    wizard_button->setToolTip(tr("5-second stillness check to tune smoothing and verify PS4 stereo alignment. "
                                 "No tape measure needed."));
    calibration_summary_ = new QLabel(tracking_group);
    calibration_summary_->setWordWrap(true);
    auto* cal_row = row_layout();
    cal_row->addWidget(wizard_button);
    cal_row->addWidget(calibration_summary_, 1);
    tracking_form->addRow(tr("Calibration"), wrap(tracking_group, cal_row));

    // Status
    auto* status_group = new QGroupBox(tr("Status"), setup_page);
    auto* status_layout = new QVBoxLayout(status_group);
    status_layout->setSpacing(4);

    status_headline_ = new QLabel(tr("Tracker offline"), status_group);
    status_headline_->setTextFormat(Qt::RichText);

    status_details_ = new QLabel(QString(), status_group);
    status_details_->setFont(mono);
    status_details_->setTextFormat(Qt::PlainText);
    status_details_->setWordWrap(true);

    status_message_ = new QLabel(QString(), status_group);
    status_message_->setWordWrap(true);
    status_layout->addWidget(status_headline_);
    status_layout->addWidget(status_details_);
    status_layout->addWidget(status_message_);

    // Advanced tab: Capture & NeuralNet
    auto* capture_group = new QGroupBox(tr("Capture & NeuralNet"), advanced_page);
    auto* capture_form = form_for(capture_group);
    auto_mode_ = new QCheckBox(tr("Use the camera's delivered size"), capture_group);
    auto_mode_->setToolTip(tr("Recommended. Manual width and height are only used when turned off."));
    capture_form->addRow(tr("Capture mode"), auto_mode_);

    request_width_ = make_int(capture_group, 320, 4096, 4, QStringLiteral(" px"));
    request_height_ = make_int(capture_group, 200, 4096, 4, QStringLiteral(" px"));
    request_fps_ = make_int(capture_group, 1, 240, 1, QStringLiteral(" fps"));
    auto* request_row = row_layout();
    request_row->addWidget(request_width_);
    request_row->addWidget(new QLabel(tr("×"), capture_group));
    request_row->addWidget(request_height_);
    request_row->addWidget(new QLabel(tr("at"), capture_group));
    request_row->addWidget(request_fps_);
    capture_form->addRow(tr("Size / rate"), wrap(capture_group, request_row));

    layout_ = new QComboBox(capture_group);
    layout_->addItem(tr("Side by side"), int(CompositeLayout::SideBySide));
    layout_->addItem(tr("Over and under"), int(CompositeLayout::OverUnder));
    eye_order_ = new QComboBox(capture_group);
    eye_order_->addItem(tr("Left eye first"), int(EyeOrder::FirstIsLeft));
    eye_order_->addItem(tr("Right eye first"), int(EyeOrder::FirstIsRight));
    auto* layout_row = row_layout();
    layout_row->addWidget(layout_, 1);
    layout_row->addWidget(eye_order_, 1);
    capture_form->addRow(tr("Stereo split"), wrap(capture_group, layout_row));

    pose_model_ = new QComboBox(capture_group);
    const QDir models(OPENTRACK_BASE_PATH + QStringLiteral(OPENTRACK_LIBRARY_PATH) + QStringLiteral("models"));
    for (const QString& name : models.entryList({ QStringLiteral("head-pose-*.onnx") }, QDir::Files, QDir::Name))
        pose_model_->addItem(name);
    pose_model_->setToolTip(tr("The pose network run on each eye's head patch."));
    capture_form->addRow(tr("Pose model"), pose_model_);

    num_threads_ = make_int(capture_group, 1, 16, 1);
    num_threads_->setToolTip(tr("Total ONNX Runtime worker threads, split across both eyes in parallel."));
    min_score_ = make_percent(capture_group);
    min_score_->setToolTip(tr("Localizer confidence needed to acquire the head."));
    auto* perf_row = row_layout();
    perf_row->addWidget(num_threads_);
    perf_row->addSpacing(8);
    perf_row->addWidget(new QLabel(tr("Min. score"), capture_group));
    perf_row->addWidget(min_score_);
    capture_form->addRow(tr("Threads"), wrap(capture_group, perf_row));

    // Advanced tab: Stereo & Neck Geometry
    auto* stereo_group = new QGroupBox(tr("Stereo & Neck Geometry"), advanced_page);
    auto* stereo_form = form_for(stereo_group);

    fov_ = make_double(stereo_group, 10., 160., 1, 1., QStringLiteral(" °"));
    fov_->setToolTip(tr("Diagonal field of view of one eye (PS4 Camera default: 83.2°)."));
    baseline_ = make_double(stereo_group, 0., 300., 1, 1., QStringLiteral(" mm"));
    baseline_->setToolTip(tr("Distance between the two lenses (PS4 Camera default: 79.5 mm)."));
    auto* lens_row = row_layout();
    lens_row->addWidget(fov_, 1);
    lens_row->addSpacing(8);
    lens_row->addWidget(new QLabel(tr("Baseline"), stereo_group));
    lens_row->addWidget(baseline_, 1);
    stereo_form->addRow(tr("Eye FOV (diag)"), wrap(stereo_group, lens_row));

    stereo_weight_ = make_percent(stereo_group);
    stereo_weight_->setToolTip(tr("How much stereo disparity depth outweighs head-size depth."));
    stereo_form->addRow(tr("Stereo weight"), stereo_weight_);

    offset_fwd_ = make_double(stereo_group, -500., 500., 1, 10., QStringLiteral(" mm"));
    offset_fwd_->setToolTip(tr("Neck joint forward/back offset (negative is behind the face)."));
    offset_up_ = make_double(stereo_group, -500., 500., 1, 10., QStringLiteral(" mm"));
    offset_right_ = make_double(stereo_group, -500., 500., 1, 10., QStringLiteral(" mm"));
    auto* offset_row = row_layout();
    offset_row->addWidget(offset_fwd_);
    offset_row->addWidget(offset_up_);
    offset_row->addWidget(offset_right_);
    stereo_form->addRow(tr("Neck (F / U / R)"), wrap(stereo_group, offset_row));

    auto* reset_ps4_btn = new QPushButton(tr("Reset PS4 Camera defaults"), stereo_group);
    reset_ps4_btn->setAutoDefault(false);
    reset_ps4_btn->setToolTip(tr("Restore measured PS4 Camera defaults: 83.2° FOV, 79.5 mm baseline, Right eye first."));
    stereo_form->addRow(QString(), reset_ps4_btn);

    setup_layout->addWidget(camera_group);
    setup_layout->addWidget(tracking_group);
    setup_layout->addWidget(status_group);
    setup_layout->addStretch(1);

    advanced_layout->addWidget(capture_group);
    advanced_layout->addWidget(stereo_group);
    advanced_layout->addStretch(1);

    tabs->addTab(setup_page, tr("Setup"));
    tabs->addTab(advanced_page, tr("Advanced"));

    // Ties. Every field below writes straight through to the settings bundle, so
    // the tracker picks the value up on its next start.
    options::tie_setting(settings_.camera_name, camera_);
    options::tie_setting(settings_.input_mode, input_mode_);
    options::tie_setting(settings_.auto_mode, auto_mode_);
    options::tie_setting(settings_.layout, layout_);
    options::tie_setting(settings_.eye_order, eye_order_);
    options::tie_setting(settings_.pose_model, pose_model_);
    options::tie_setting(settings_.requested_width, request_width_);
    options::tie_setting(settings_.requested_height, request_height_);
    options::tie_setting(settings_.requested_fps, request_fps_);
    options::tie_setting(settings_.num_threads, num_threads_);
    options::tie_setting(settings_.eye_fov_deg, fov_);
    options::tie_setting(settings_.baseline_mm, baseline_);
    options::tie_setting(settings_.offset_fwd_mm, offset_fwd_);
    options::tie_setting(settings_.offset_up_mm, offset_up_);
    options::tie_setting(settings_.offset_right_mm, offset_right_);
    options::tie_setting(settings_.afk_enabled, afk_enabled_);
    options::tie_setting(settings_.afk_timeout_s, afk_after_);

    // The two confidence values live as 0..1 and read as percentages here.
    options::tie_setting(settings_.min_score, this, [this](double value) {
        min_score_->setValue(value * 100.);
    });
    connect(min_score_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double percent) {
        settings_.min_score = percent / 100.;
    });

    options::tie_setting(settings_.stereo_weight, this, [this](double value) {
        stereo_weight_->setValue(value * 100.);
    });
    connect(stereo_weight_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double percent) {
        settings_.stereo_weight = percent / 100.;
    });

    // Smoothing is a slider because the value is a feel, not a number to type.
    options::tie_setting(settings_.smoothing, this, [this](double value) { set_smoothing_display(value); });
    connect(smoothing_, &QSlider::valueChanged, this, [this](int pos) {
        set_smoothing_display(pos / 100.);
        settings_.smoothing = pos / 100.;
    });

    connect(camera_refresh_, &QPushButton::clicked, this, [this] { reload_cameras(); });
    connect(camera_, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int) {
        update_calibration_summary();
        poll_status();
    });
    connect(input_mode_, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int) {
        update_mode_fields();
        update_calibration_summary();
    });
    connect(auto_mode_, &QCheckBox::toggled, this, [this](bool) { update_mode_fields(); });
    connect(afk_enabled_, &QCheckBox::toggled, this, [this](bool on) { afk_after_->setEnabled(on); });
    afk_after_->setEnabled(afk_enabled_->isChecked());

    connect(wizard_button, &QPushButton::clicked, this, [this] {
        if (tracker_ && !Tracker::alive(tracker_)) tracker_ = nullptr;
        CalibrationWizard wizard(tracker_, settings_, this);
        wizard.exec();
        // The wizard saves the calibrated profile values directly; refresh the
        // normal controls and the persistent-value summary when it returns.
        {
            const QSignalBlocker block_fov(fov_);
            fov_->setValue(double(settings_.eye_fov_deg));
        }
        {
            const QSignalBlocker block_baseline(baseline_);
            baseline_->setValue(double(settings_.baseline_mm));
        }
        {
            const QSignalBlocker block_order(eye_order_);
            const int idx = eye_order_->findData(int(EyeOrder(settings_.eye_order)));
            if (idx >= 0) eye_order_->setCurrentIndex(idx);
        }
        set_smoothing_display(double(settings_.smoothing));
        update_calibration_summary();
        poll_status();
    });

    connect(reset_ps4_btn, &QPushButton::clicked, this, [this] {
        settings_.eye_fov_deg = 83.2;
        settings_.baseline_mm = 79.5;
        settings_.eye_order = EyeOrder::FirstIsRight;
        settings_.offset_fwd_mm = -150.0;
        settings_.offset_up_mm = 0.0;
        settings_.offset_right_mm = 0.0;
        settings_.b->save();
        {
            const QSignalBlocker b1(fov_), b2(baseline_), b3(eye_order_), b4(offset_fwd_), b5(offset_up_),
                b6(offset_right_);
            fov_->setValue(83.2);
            baseline_->setValue(79.5);
            const int idx = eye_order_->findData(int(EyeOrder::FirstIsRight));
            if (idx >= 0) eye_order_->setCurrentIndex(idx);
            offset_fwd_->setValue(-150.0);
            offset_up_->setValue(0.0);
            offset_right_->setValue(0.0);
        }
        update_calibration_summary();
    });

    connect(fov_, &QDoubleSpinBox::valueChanged, this, [this](double) { update_calibration_summary(); });
    connect(baseline_, &QDoubleSpinBox::valueChanged, this, [this](double) { update_calibration_summary(); });
    connect(fov_, &QDoubleSpinBox::editingFinished, this, [this] { settings_.b->save(); });
    connect(baseline_, &QDoubleSpinBox::editingFinished, this, [this] { settings_.b->save(); });

    update_mode_fields();
    update_calibration_summary();
}

void TrackerDialog::reload_cameras()
{
    const QString previous = camera_->currentText();

    int index = -1;
    {
        const QSignalBlocker blocker(camera_);
        camera_->clear();
        for (const QString& name : video::camera_names())
            camera_->addItem(name);
        index = camera_->findText(previous);
        if (index < 0 && camera_->count() > 0) index = 0;
        camera_->setCurrentIndex(index);
    }

    // A camera that has gone is replaced by the one that is there, which is the
    // choice the tracker would fall back to anyway.
    if (index >= 0 && camera_->currentText() != previous) settings_.camera_name = camera_->currentText();

    poll_status();
}

void TrackerDialog::update_mode_fields()
{
    // The size comes from the feed, but the frame rate is requested either way.
    const bool manual = !auto_mode_->isChecked();
    request_width_->setEnabled(manual);
    request_height_->setEnabled(manual);

    const bool forced_mono = input_mode_ && InputMode(input_mode_->currentData().toInt()) == InputMode::Monocular;
    layout_->setEnabled(!forced_mono);
    baseline_->setEnabled(!forced_mono);
    stereo_weight_->setEnabled(!forced_mono);
}

void TrackerDialog::set_smoothing_display(double value)
{
    const int pos = std::clamp(int(std::lround(value * 100.)), 0, 95);
    {
        const QSignalBlocker blocker(smoothing_);
        smoothing_->setValue(pos);
    }

    QString word;
    if (pos <= 0)
        word = tr("off");
    else if (pos < 30)
        word = tr("light");
    else if (pos < 60)
        word = tr("balanced");
    else if (pos < 85)
        word = tr("strong");
    else
        word = tr("maximum");
    smoothing_value_->setText(tr("%1 % · %2").arg(pos).arg(word));
}

void TrackerDialog::register_tracker(ITracker* tracker)
{
    tracker_ = static_cast<Tracker*>(tracker);
    poll_status();
}

void TrackerDialog::unregister_tracker()
{
    tracker_ = nullptr;
}

void TrackerDialog::save()
{
    settings_.b->save();
}

void TrackerDialog::reload()
{
    settings_.b->reload();
}

bool TrackerDialog::embeddable() noexcept
{
    return true;
}

void TrackerDialog::poll_status()
{
    // The pointer came from register_tracker() and is not ours to keep alive:
    // OpenTrack destroys the tracker before it always tells the dialog. Drop a
    // stale pointer instead of calling into freed memory.
    if (tracker_ && !Tracker::alive(tracker_)) tracker_ = nullptr;

    if (!tracker_)
    {
        status_headline_->setText(QStringLiteral("<b>%1</b>").arg(tr("Tracker offline")));
        status_details_->setText(QString());
        if (camera_->count() == 0)
        {
            feed_value_->setText(tr("No cameras reported by OpenTrack's video backend."));
            status_message_->setText(tr("Press Refresh after connecting the PS4 camera."));
        }
        else
        {
            const QString cached_cam = settings_.detected_camera;
            const bool same_cam = cached_cam.isEmpty() || cached_cam == camera_->currentText();
            const int width = same_cam ? int(settings_.detected_width) : 0;
            const int height = same_cam ? int(settings_.detected_height) : 0;
            feed_value_->setText(width > 0 && height > 0
                                     ? tr("Last seen %1 × %2. Start tracking to refresh it.").arg(width).arg(height)
                                     : tr("Start tracking to read the feed."));
            status_message_->setText(tr("Start tracking to see live camera and pose details."));
        }
        return;
    }

    const TrackerStats stats = tracker_->stats();

    if (stats.afk)
        status_headline_->setText(
            QStringLiteral("<b style=\"color:#d6a419;\">● %1</b>").arg(tr("No head — holding the centre pose")));
    else if (stats.tracking)
        status_headline_->setText(QStringLiteral("<b style=\"color:#3fae5a;\">● %1</b>").arg(tr("Tracking")));
    else
        status_headline_->setText(
            QStringLiteral("<b style=\"color:#d6a419;\">● %1</b>").arg(tr("Waiting for a head")));

    if (stats.frame_width <= 0 || stats.frame_height <= 0)
    {
        feed_value_->setText(tr("Waiting for the first frame…"));
        status_details_->setText(QString());
    }
    else
    {
        feed_value_->setText(tr("%1 × %2 · %3 ch · crop %4 × %5")
                                 .arg(stats.frame_width)
                                 .arg(stats.frame_height)
                                 .arg(stats.channels)
                                 .arg(stats.eye_width)
                                 .arg(stats.eye_height));

        if (stats.monocular_mode)
        {
            status_details_->setText(
                tr("score %1 · %2 fps · processing %3 ms · depth %4 mm · %5")
                        .arg(double(stats.left_score), 0, 'f', 2)
                        .arg(stats.fps, 0, 'f', 1)
                        .arg(stats.processing_ms, 0, 'f', 1)
                        .arg(stats.depth_mm, 0, 'f', 0)
                        .arg(stats.extracted_left_eye ? tr("monocular (left eye from SBS)") : tr("monocular"))
                    + QLatin1Char('\n')
                    + tr("X %1 · Y %2 · Z %3 cm · yaw %4° · pitch %5° · roll %6°")
                          .arg(stats.tx_cm, 0, 'f', 1)
                          .arg(stats.ty_cm, 0, 'f', 1)
                          .arg(stats.tz_cm, 0, 'f', 1)
                          .arg(stats.yaw_deg, 0, 'f', 1)
                          .arg(stats.pitch_deg, 0, 'f', 1)
                          .arg(stats.roll_deg, 0, 'f', 1));
        }
        else
        {
            status_details_->setText(
                tr("L %1 · R %2 · %3 fps · processing %4 ms · residual %5 px · %6")
                        .arg(double(stats.left_score), 0, 'f', 2)
                        .arg(double(stats.right_score), 0, 'f', 2)
                        .arg(stats.fps, 0, 'f', 1)
                        .arg(stats.processing_ms, 0, 'f', 1)
                        .arg(double(stats.stereo_residual_px), 0, 'f', 1)
                        .arg(stats.stereo_used ? tr("stereo fusion") : tr("monocular"))
                    + QLatin1Char('\n')
                    + tr("X %1 · Y %2 · Z %3 cm · yaw %4° · pitch %5° · roll %6°")
                          .arg(stats.tx_cm, 0, 'f', 1)
                          .arg(stats.ty_cm, 0, 'f', 1)
                          .arg(stats.tz_cm, 0, 'f', 1)
                          .arg(stats.yaw_deg, 0, 'f', 1)
                          .arg(stats.pitch_deg, 0, 'f', 1)
                          .arg(stats.roll_deg, 0, 'f', 1));
        }
    }

    status_message_->setText(stats.message);

    // The calibration note comes from the tracker, and the tracker only exists
    // while OpenTrack is running, so it is refreshed with the rest of the live
    // status rather than once in the constructor.
    update_calibration_summary();
}

void TrackerDialog::update_calibration_summary()
{
    if (tracker_ && Tracker::alive(tracker_))
    {
        const QString note = tracker_->stats().calibration_note;
        if (!note.isEmpty())
        {
            calibration_summary_->setText(note);
            return;
        }
    }

    const QString cam_name = camera_ ? camera_->currentText() : QString(settings_.camera_name);
    const bool ps4_cam = is_ps4_camera_name(cam_name);
    const bool forced_mono = input_mode_ && InputMode(input_mode_->currentData().toInt()) == InputMode::Monocular;

    if (!ps4_cam)
    {
        calibration_summary_->setText(
            tr("Single-camera mode ready (Lens FOV %1°)").arg(double(settings_.eye_fov_deg), 0, 'f', 1));
    }
    else if (forced_mono)
    {
        calibration_summary_->setText(
            tr("PS4 monocular ready (Lens FOV %1°)").arg(double(settings_.eye_fov_deg), 0, 'f', 1));
    }
    else
    {
        calibration_summary_->setText(tr("Built-in PS4 defaults ready (FOV %1°, baseline %2 mm)")
                                          .arg(double(settings_.eye_fov_deg), 0, 'f', 1)
                                          .arg(double(settings_.baseline_mm), 0, 'f', 1));
    }
}

} // namespace ps4_stereo
