#pragma once

#include <QStandardPaths>
#include <QString>

namespace ps4_stereo
{

// The saved calibration, beside the other per user files this plugin owns. The
// module folder is inside Program Files and read only, so a profile cannot live
// next to the DLL.
inline QString calibration_profile_path()
{
    const QString directory = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation);
    if (directory.isEmpty()) return QString();
    return directory + QStringLiteral("/ps4-stereo-calibration.txt");
}

} // namespace ps4_stereo
