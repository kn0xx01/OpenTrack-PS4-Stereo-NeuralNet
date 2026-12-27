#pragma once

#include "image/gray_image.hpp"

namespace ps4_stereo
{

// Which half of the composite frame holds the left eye.
enum class EyeOrder
{
    FirstIsLeft = 0,
    FirstIsRight = 1,
};

enum class CompositeLayout
{
    SideBySide = 0,
    OverUnder = 1,
};

// How the tracker interprets the incoming camera frame.
enum class InputMode
{
    // Inspect PSCam4Win metadata and the delivered frame aspect ratio: wide SBS
    // composites (>= 2.4:1) or PSCam4Win Side-by-Side run dual-eye stereo;
    // single-lens PS4 feeds and regular webcams run monocular.
    Auto = 0,
    // Always split the frame into two eyes (Side-by-Side or Over-Under).
    Stereo = 1,
    // Single-camera monocular tracking. On a single-lens camera or regular
    // webcam, uses the whole frame; on a wide SBS stereo feed (e.g. 2560x800),
    // crops the left eye directly without switching PSCam4Win.
    Monocular = 2,
};

struct FeedModeDecision
{
    bool monocular = false;
    // True when running monocular on a composite stereo frame (extract one eye
    // half instead of analysing the full composite).
    bool extract_left_from_composite = false;
    CompositeLayout layout = CompositeLayout::SideBySide;
};

// Decides whether a delivered frame should be tracked as stereo, full-frame
// monocular, or left-eye-from-SBS monocular. The delivered frame geometry
// always overrides stale hints for unmistakably wide (>= 2.4:1) feeds.
FeedModeDecision resolve_feed_mode(InputMode requested_mode, CompositeLayout configured_layout, int frame_width,
                                   int frame_height, bool pscam_hint_valid, bool pscam_hint_sbs);

// Non-owning views of both eyes. The views point into the composite buffer.
struct EyeViews
{
    ImageView left;
    ImageView right;
};

// Splits a composite stereo frame. The split dimension is rounded down to an
// even number of pixels: a trailing odd column (or row) is dropped, which keeps
// pixel rows aligned and never shifts the two halves relative to each other.
// Returns false for frames too small to contain two halves.
bool split_composite(const ImageView& composite, CompositeLayout layout, EyeOrder eye_order, EyeViews& output);

const char* describe(CompositeLayout layout);
const char* describe(InputMode mode);

} // namespace ps4_stereo
