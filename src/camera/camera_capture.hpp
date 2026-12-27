#pragma once

#include "video/camera.hpp"

#include <QString>

#include <memory>

namespace ps4_stereo
{

struct CameraModeHint
{
    int width = 0;
    int height = 0;
    int fps = 0;
    bool side_by_side = false;
};

// True when the camera name belongs to a PSCam4Win PS4 Camera virtual endpoint.
bool is_ps4_camera_name(const QString& camera_name);

// Reads PSCam4Win's persisted PS4 mode when matching PS4 Camera profiles
// agree. `side_by_side` distinguishes a composite from a one-eye view; the
// delivered frame remains authoritative for actual geometry.
bool pscam4win_mode_hint(const QString& camera_name, CameraModeHint& hint);

// Owns the OpenTrack video camera used for the PS4 stereo camera. Frames are
// borrowed from the backend and stay valid until the next grab().
class CameraCapture
{
public:
    CameraCapture() = default;
    CameraCapture(const CameraCapture&) = delete;
    CameraCapture& operator=(const CameraCapture&) = delete;
    ~CameraCapture();

    // Width and height of zero ask the backend for the camera's own mode. With
    // fallback_to_default, a mode the driver will not take is retried as the
    // camera's default before the start is reported as failed.
    bool start(const QString& camera_name, int width, int height, int fps, bool use_mjpeg, bool force_gray,
               bool fallback_to_default, QString& error);
    void stop();

    bool is_open() const;
    const video::frame* grab();
    QString name() const { return name_; }

private:
    std::unique_ptr<video::impl::camera> camera_;
    QString name_;
};

} // namespace ps4_stereo
