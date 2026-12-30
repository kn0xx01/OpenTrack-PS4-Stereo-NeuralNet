#pragma once

#include "image/gray_image.hpp"
#include "pose/pose_math.hpp"

#include <memory>
#include <string>

namespace ps4_stereo
{

// BoundingBoxF, EyeObservation and the pose types come from pose_math.hpp.

// Runs head-localizer.onnx: finds the head in a full eye image.
class HeadLocalizer
{
public:
    HeadLocalizer();
    ~HeadLocalizer();
    HeadLocalizer(const HeadLocalizer&) = delete;
    HeadLocalizer& operator=(const HeadLocalizer&) = delete;

    bool load(const std::string& model_path, int threads, std::string& error);
    bool loaded() const;

    // `score` is the probability of a head being present, `box` is in pixels of
    // `image`. The view is the working image as delivered: the model scales it
    // to its own input size, so callers do not prepare a resized copy. Returns
    // false when the model is not loaded or rejected the frame.
    bool run(const ImageView& image, float& score, BoundingBoxF& box, std::string& error);

    // Runs the localizer on a cropped search sub-window of `image` (smart-zoom
    // epipolar recovery) and maps the detected box back into `image` pixels.
    bool run_roi(const ImageView& image, const BoundingBoxF& search_roi, float& score, BoundingBoxF& box,
                 std::string& error);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Runs a head-pose-*.onnx model on one eye's head patch.
class HeadPoseEstimator
{
public:
    HeadPoseEstimator();
    ~HeadPoseEstimator();
    HeadPoseEstimator(const HeadPoseEstimator&) = delete;
    HeadPoseEstimator& operator=(const HeadPoseEstimator&) = delete;

    bool load(const std::string& model_path, int threads, std::string& error);
    bool loaded() const;
    // Version recorded in the model metadata; affects the rotation convention.
    int model_version() const;

    // `observation` carries the rotation in image space, the head center in
    // pixels and the head size in pixels. Returns false when there is no usable
    // result for this patch.
    bool run(const ImageView& image, const BoundingBoxF& box, EyeObservation& observation, std::string& error);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ps4_stereo
