#include "pose/afk_hold.hpp"

#include <algorithm>
#include <cmath>

namespace ps4_stereo
{
namespace
{

PoseEuler scaled(const PoseEuler& pose, float weight)
{
    PoseEuler out;
    out.yaw_deg = pose.yaw_deg * double(weight);
    out.pitch_deg = pose.pitch_deg * double(weight);
    out.roll_deg = pose.roll_deg * double(weight);
    out.tx_cm = pose.tx_cm * double(weight);
    out.ty_cm = pose.ty_cm * double(weight);
    out.tz_cm = pose.tz_cm * double(weight);
    return out;
}

} // namespace

void AfkHold::reset()
{
    lost_s_ = 0.f;
    weight_ = 1.f;
    live_ = {};
}

AfkHold::Output AfkHold::update(bool have_pose, const PoseEuler& live, float dt_s, const AfkSettings& settings)
{
    Output output;
    const float dt = std::isfinite(dt_s) && dt_s > 0.f ? dt_s : 0.f;
    // Count the full elapsed loss time, but bound a single fade step after a
    // stalled camera read so a pause cannot make the returning pose jump.
    const float ease_dt = std::min(dt, 0.25f);

    if (have_pose) live_ = live;

    if (!settings.enabled)
    {
        // Nothing changes: a frame with a pose is published, one without is not.
        lost_s_ = have_pose ? 0.f : lost_s_ + dt;
        weight_ = 1.f;
        output.publish = have_pose;
        output.pose = live_;
        return output;
    }

    const float ease = settings.ease_s > 1e-3f ? settings.ease_s : 1e-3f;

    if (have_pose)
    {
        lost_s_ = 0.f;
        // The head is back: bring the live pose in over the same time it went
        // out, so the view does not step from the centre to a head that was
        // somewhere else. The first frame after a hold is still close to zero,
        // which is what stops the jump this option exists to remove.
        weight_ = std::min(1.f, weight_ + ease_dt / ease);
    }
    else
    {
        lost_s_ += dt;
        // Still inside the hold window, and nothing has been eased yet: publish
        // nothing, so the last value stays exactly as before.
        if (weight_ >= 1.f && lost_s_ < std::max(settings.timeout_s, 0.f))
        {
            output.pose = live_;
            return output;
        }
        weight_ = std::max(0.f, weight_ - ease_dt / ease);
    }

    output.publish = true;
    output.pose = scaled(live_, weight_);
    output.centred = weight_ <= 0.f;
    return output;
}

} // namespace ps4_stereo
