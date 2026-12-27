#pragma once

// Decisions of the per eye detection loop, free of Qt and images so they can be
// tested on their own: score hysteresis, the pose box gate, the retry window and
// the re-localization cadence.

#include "pose/pose_math.hpp"

namespace ps4_stereo
{

struct EyeTrackingThresholds
{
    // A head that is already tracked survives a lower localizer score than a new
    // one needs, so a dip near the boundary does not restart acquisition.
    float acquire_score = 0.5f;
    float keep_score = 0.35f;
    // Consecutive failed pose runs tolerated before the eye gives the head up.
    int allowed_missed_frames = 3;
    // The localizer runs this often while an eye is tracking: it refreshes the
    // reported score and preview box, and it is the only witness to a pose box
    // that crept off the head.
    int relocalize_frames = 5;
    // Largest size change of the pose box accepted between two frames.
    float max_box_size_jump = 0.3f;
    // How far the localizer's box centre may sit from the pose box centre before
    // the two count as different heads, as a fraction of the localizer box's
    // larger side. Half its side is the default.
    float max_localizer_offset = 0.5f;
    // Smallest box that may be acquired, as a fraction of the image width. The
    // fixed 32 px it replaces was five percent of the old 640 wide analysis
    // image, so a head too small to localize stays rejected at any resolution.
    float min_acquire_box_fraction = 0.05f;
};

// Hysteresis: `already_tracked` selects the lower keep threshold.
bool localizer_score_passes(float score, bool already_tracked, const EyeTrackingThresholds& thresholds);

// True when the localizer found a box large enough to be a head rather than
// noise, in proportion to the working image rather than in fixed pixels.
bool box_is_acquirable(const BoundingBoxF& box, int image_width, const EyeTrackingThresholds& thresholds);

// Accepts the box the pose network reports as the next search region: it may
// move freely, but may not change size by more than max_box_size_jump in one
// frame and has to stay at least half inside the image.
bool accept_pose_box(const BoundingBoxF& previous, const BoundingBoxF& candidate, int image_width, int image_height,
                     const EyeTrackingThresholds& thresholds);

// True on the frame the eye stops retrying after consecutive pose failures.
bool pose_failure_gives_up(int missed_frames, const EyeTrackingThresholds& thresholds);

// Whether the localizer's box still describes the head the pose box is on. The
// two are annotated differently and the localizer's is the looser one, so they
// agree when their centres are close in the localizer's own scale, not when the
// boxes match. A missing box cannot disagree.
bool localizer_agrees_with_pose_box(const BoundingBoxF& pose, const BoundingBoxF& localizer,
                                    const EyeTrackingThresholds& thresholds);

// True when the frames since the last good localization call for a new one.
bool relocalization_due(int frames_since_localization, const EyeTrackingThresholds& thresholds);

} // namespace ps4_stereo
