#pragma once

#include "pose/pose_math.hpp"

namespace ps4_stereo
{

// Settings for what the tracker publishes while no frame finds a head.
struct AfkSettings
{
    bool enabled = false;
    // A gap shorter than this is held exactly as it always was: a blink, a hand
    // across the face or one missed frame must not move the view.
    float timeout_s = 5.f;
    // Time the crossfade to, and back from, the centre pose takes.
    float ease_s = 0.5f;
};

// Keeps the published pose from freezing when both eyes lose the head.
//
// Without this, the plugin keeps publishing the last pose for ever, so a head
// that leaves the picture leaves the view where it was, and the view jumps when
// the head comes back from somewhere else. This holds the pose through a short
// gap, then eases it to the centre pose - the same all-zero pose the tracker
// publishes after Center - and eases back out when the head returns.
//
// The centre pose is all zeros in published units, so the output is the last
// live pose scaled by a weight between 1 (live) and 0 (centre). Keeping the
// whole behaviour in that one number is what makes it easy to test.
class AfkHold
{
public:
    struct Output
    {
        // False means "publish nothing this frame", so the last value stays, as
        // it did before the option existed.
        bool publish = false;
        PoseEuler pose;
        // True when the output is the centre pose: no head, and no part of the
        // last one left in it.
        bool centred = false;
    };

    void reset();

    // `have_pose` says whether fusion produced a pose this frame, and `live` is
    // the pose the tracker would publish for it. `dt_s` is elapsed time; the
    // timeout counts long stalls while fade steps stay bounded.
    Output update(bool have_pose, const PoseEuler& live, float dt_s, const AfkSettings& settings);

    // How much of the last live pose is being published: 1 live, 0 centre.
    float weight() const { return weight_; }

    // Seconds since the last fused pose. Zero while a head is followed.
    float lost_seconds() const { return lost_s_; }

private:
    float lost_s_ = 0.f;
    float weight_ = 1.f;
    PoseEuler live_;
};

} // namespace ps4_stereo
