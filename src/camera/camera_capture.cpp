#include "camera/camera_capture.hpp"

#include <QObject>

#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace ps4_stereo
{
namespace
{

#ifdef _WIN32
bool read_dword(HKEY key, const wchar_t* name, DWORD& value)
{
    DWORD type = 0;
    DWORD size = sizeof(value);
    return RegQueryValueExW(key, name, nullptr, &type, reinterpret_cast<BYTE*>(&value), &size) == ERROR_SUCCESS
        && type == REG_DWORD && size == sizeof(value);
}
#endif

bool open_camera(const QString& camera_name, int width, int height, int fps, bool use_mjpeg, bool force_gray,
                 std::unique_ptr<video::impl::camera>& camera)
{
    camera = video::make_camera(camera_name);
    if (!camera) return false;

    video::impl::camera::info requested{};
    if (width > 0 && height > 0)
    {
        requested.width = width;
        requested.height = height;
    }
    if (fps > 0) requested.fps = fps;
    requested.use_mjpeg = use_mjpeg;
    if (force_gray) requested.num_channels = video::impl::camera::info::channels_gray;

    if (!camera->start(requested))
    {
        camera.reset();
        return false;
    }
    return true;
}

} // namespace

bool is_ps4_camera_name(const QString& camera_name)
{
    // Match both "PS4 Camera" and localized Windows Virtual Camera suffixes
    // such as "PS4 Camera (Câmara Virtual do Windows)" or split endpoints
    // "PS4 Camera (Left)" / "PS4 Camera (Right)".
    return camera_name.startsWith(QStringLiteral("PS4 Camera"), Qt::CaseInsensitive);
}

bool pscam4win_mode_hint(const QString& camera_name, CameraModeHint& hint)
{
    hint = {};
#ifdef _WIN32
    // PSCam4Win's split-camera names are monocular endpoints and must not be
    // interpreted as a composite stereo feed.
    if (camera_name.contains(QStringLiteral("(Left)"), Qt::CaseInsensitive)
        || camera_name.contains(QStringLiteral("(Right)"), Qt::CaseInsensitive))
    {
        hint.width = 1280;
        hint.height = 800;
        hint.fps = 60;
        return true;
    }
    if (!is_ps4_camera_name(camera_name)) return false;

    int matches = 0;
    CameraModeHint selected_mode;
    bool conflicting_modes = false;
    for (int slot = 0; slot < 8; ++slot)
    {
        std::wstring path = L"SOFTWARE\\PSCam4Win";
        if (slot > 0) path += L"\\Camera" + std::to_wstring(slot);

        HKEY key = nullptr;
        if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, path.c_str(), 0, KEY_READ, &key) != ERROR_SUCCESS) continue;

        DWORD width = 0, height = 0, fps = 0, view = 0, split = 0;
        const bool complete = read_dword(key, L"Width", width) && read_dword(key, L"Height", height)
            && read_dword(key, L"Fps", fps) && read_dword(key, L"Ps4View", view)
            && read_dword(key, L"Ps4Split", split);
        RegCloseKey(key);

        // Ps4View 2 is SideBySide in PSCam4Win; 0 and 1 are single-eye views.
        // Unused PSCam4Win slots default to 640x480 (PS3 Eye); PS4 Camera modes
        // use 800-line (2560x800 / 1280x800) or 400-line (1280x400 / 640x400)
        // geometry.
        const bool ps4_full_res = height == 800 && (width == 1280 || width == 2560);
        const bool ps4_half_res = height == 400 && (width == 640 || width == 1280);
        if (complete && fps > 0 && (ps4_full_res || ps4_half_res) && view <= 2)
        {
            ++matches;
            CameraModeHint mode;
            mode.width = int(width);
            mode.height = int(height);
            mode.fps = int(fps);
            mode.side_by_side = view == 2 && split == 0;
            if (matches == 1)
                selected_mode = mode;
            else if (mode.width != selected_mode.width || mode.height != selected_mode.height
                     || mode.fps != selected_mode.fps || mode.side_by_side != selected_mode.side_by_side)
                conflicting_modes = true;
        }
    }

    // The camera API exposes only a friendly name, not PSCam4Win's slot. Multiple
    // slots are safe when they agree; reject conflicting modes instead of guessing.
    if (matches == 0 || conflicting_modes)
    {
        hint = {};
        return false;
    }
    hint = selected_mode;
    return true;
#else
    (void) camera_name;
    return false;
#endif
}

CameraCapture::~CameraCapture()
{
    stop();
}

bool CameraCapture::start(const QString& camera_name, int width, int height, int fps, bool use_mjpeg, bool force_gray,
                          bool fallback_to_default, QString& error)
{
    stop();

    if (camera_name.isEmpty())
    {
        error = QObject::tr("No camera selected. Choose a camera in the tracker settings.");
        return false;
    }

    bool opened = open_camera(camera_name, width, height, fps, use_mjpeg, force_gray, camera_);

    // A camera that ignores the requested size is fine: the delivered frame
    // decides the geometry. One that refuses to start at all may still take its
    // own default size (or default frame rate for 30 fps webcams when 60 fps
    // was asked for), which is what automatic capture is after.
    if (!opened && fallback_to_default && (width > 0 || height > 0))
        opened = open_camera(camera_name, 0, 0, fps, use_mjpeg, force_gray, camera_);
    if (!opened && fallback_to_default && fps > 0)
        opened = open_camera(camera_name, 0, 0, 0, use_mjpeg, force_gray, camera_);

    if (!opened)
    {
        if (is_ps4_camera_name(camera_name))
        {
            error = QObject::tr("Could not start camera \"%1\". Check that PSCam4Win is running and the camera is "
                                "not already claimed exclusively by another program.")
                        .arg(camera_name);
        }
        else
        {
            error = QObject::tr("Could not start camera \"%1\". Check that the camera is connected and not already "
                                "claimed exclusively by another program.")
                        .arg(camera_name);
        }
        return false;
    }

    name_ = camera_name;
    return true;
}

void CameraCapture::stop()
{
    if (camera_)
    {
        camera_->stop();
        camera_.reset();
    }
    name_.clear();
}

bool CameraCapture::is_open() const
{
    return camera_ && camera_->is_open();
}

const video::frame* CameraCapture::grab()
{
    if (!camera_) return nullptr;
    auto [frame, ok] = camera_->get_frame();
    return ok ? &frame : nullptr;
}

} // namespace ps4_stereo
