#include "tracker/eye_tracking.hpp"

#include <algorithm>
#include <cmath>

namespace ps4_stereo
{
namespace
{
// A pose box less than half inside the image was fitted to a head that is not
// all there.
constexpr float kMinVisibleFraction = 0.5f;
}

bool localizer_score_passes(float score, bool already_tracked, const EyeTrackingThresholds& thresholds)
{
    // A NaN score fails both comparisons, which is the wanted outcome.
    return score >= (already_tracked ? thresholds.keep_score : thresholds.acquire_score);
}

bool box_is_acquirable(const BoundingBoxF& box, int image_width, const EyeTrackingThresholds& thresholds)
{
    if (image_width <= 0) return false;
    const float minimum = thresholds.min_acquire_box_fraction * float(image_width);
    return box.width > minimum && box.height > minimum;
}

bool accept_pose_box(const BoundingBoxF& previous, const BoundingBoxF& candidate, int image_width, int image_height,
                     const EyeTrackingThresholds& thresholds)
{
    // An empty or non-finite box fails here, and a zero previous extent makes the
    // ratios infinite, which fails below.
    if (!(candidate.width > 0.f) || !(candidate.height > 0.f)) return false;

    // A head may come closer or turn away, but not by a third in one frame.
    if (std::fabs(candidate.width / previous.width - 1.f) > thresholds.max_box_size_jump) return false;
    if (std::fabs(candidate.height / previous.height - 1.f) > thresholds.max_box_size_jump) return false;

    const float visible_width =
        std::min(candidate.x + candidate.width, float(image_width)) - std::max(candidate.x, 0.f);
    const float visible_height =
        std::min(candidate.y + candidate.height, float(image_height)) - std::max(candidate.y, 0.f);
    const float visible = std::max(visible_width, 0.f) * std::max(visible_height, 0.f);
    return visible >= kMinVisibleFraction * candidate.width * candidate.height;
}

bool pose_failure_gives_up(int missed_frames, const EyeTrackingThresholds& thresholds)
{
    return missed_frames > thresholds.allowed_missed_frames;
}

bool relocalization_due(int frames_since_localization, const EyeTrackingThresholds& thresholds)
{
    return frames_since_localization >= thresholds.relocalize_frames;
}

bool localizer_agrees_with_pose_box(const BoundingBoxF& pose, const BoundingBoxF& localizer,
                                    const EyeTrackingThresholds& thresholds)
{
    // Nothing to compare against is not a disagreement: a run that found no head
    // must not move a box that the pose network is still fitting happily.
    if (pose.empty() || localizer.empty()) return true;

    // Size is deliberately not compared: the two nets annotate differently and the
    // localizer's box is the looser one, so only the centre is asked about, in the
    // localizer's own scale.
    const float reach = std::max(localizer.width, localizer.height) * thresholds.max_localizer_offset;
    const float dx = pose.center_x() - localizer.center_x();
    const float dy = pose.center_y() - localizer.center_y();
    return dx * dx + dy * dy <= reach * reach;
}

} // namespace ps4_stereo
