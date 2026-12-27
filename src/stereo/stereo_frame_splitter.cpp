#include "stereo/stereo_frame_splitter.hpp"

namespace ps4_stereo
{

const char* describe(CompositeLayout layout)
{
    return layout == CompositeLayout::SideBySide ? "side-by-side" : "over-under";
}

const char* describe(InputMode mode)
{
    switch (mode)
    {
    case InputMode::Auto:
        return "auto";
    case InputMode::Stereo:
        return "stereo";
    case InputMode::Monocular:
        return "monocular";
    }
    return "auto";
}

FeedModeDecision resolve_feed_mode(InputMode requested_mode, CompositeLayout configured_layout, int frame_width,
                                   int frame_height, bool pscam_hint_valid, bool pscam_hint_sbs)
{
    FeedModeDecision decision{};
    decision.layout = configured_layout;
    if (frame_width <= 0 || frame_height <= 0) return decision;

    // Dual 4:3 SBS is 2.67:1, dual 16:10 (2560x800 / 1280x400) is 3.20:1, and
    // dual 16:9 is 3.56:1. Standard single cameras (4:3, 16:10, 16:9, even 21:9
    // at 2.37:1) stay below 2.4:1.
    const bool is_wide_sbs = static_cast<long long>(frame_width) * 10 >= static_cast<long long>(frame_height) * 24;
    const bool is_sbs = is_wide_sbs || (pscam_hint_valid && pscam_hint_sbs);

    if (requested_mode == InputMode::Stereo)
    {
        decision.monocular = false;
        decision.extract_left_from_composite = false;
        decision.layout = is_wide_sbs ? CompositeLayout::SideBySide : configured_layout;
        return decision;
    }

    if (requested_mode == InputMode::Monocular)
    {
        decision.monocular = true;
        decision.extract_left_from_composite = is_sbs;
        decision.layout = is_sbs ? CompositeLayout::SideBySide : configured_layout;
        return decision;
    }

    // InputMode::Auto
    if (is_sbs)
    {
        decision.monocular = false;
        decision.extract_left_from_composite = false;
        decision.layout = CompositeLayout::SideBySide;
    }
    else
    {
        decision.monocular = true;
        decision.extract_left_from_composite = false;
    }
    return decision;
}

bool split_composite(const ImageView& composite, CompositeLayout layout, EyeOrder eye_order, EyeViews& output)
{
    output = {};
    if (!composite.valid()) return false;

    const bool horizontal = layout == CompositeLayout::SideBySide;
    const int extent = horizontal ? composite.width : composite.height;
    const int half = extent / 2;
    if (half < 2) return false;

    ImageView first;
    first.data = composite.data;
    first.width = horizontal ? half : composite.width;
    first.height = horizontal ? composite.height : half;
    first.stride = composite.row_bytes();
    first.channels = composite.channels;
    first.channel_size = composite.channel_size;

    ImageView second = first;
    if (horizontal)
        second.data = composite.data + size_t(half) * size_t(composite.channels) * size_t(composite.channel_size);
    else
        second.data = composite.data + size_t(half) * size_t(composite.row_bytes());

    if (eye_order == EyeOrder::FirstIsLeft)
    {
        output.left = first;
        output.right = second;
    }
    else
    {
        output.left = second;
        output.right = first;
    }
    return true;
}

} // namespace ps4_stereo
