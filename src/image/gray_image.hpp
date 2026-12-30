#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ps4_stereo
{

// Eight bit single channel image with tightly packed rows.
struct GrayImage
{
    int width = 0;
    int height = 0;
    std::vector<uint8_t> pixels;

    bool empty() const
    {
        return width <= 0 || height <= 0
            || pixels.size() < size_t(width) * size_t(height);
    }

    // Contents are left unspecified: every writer here fills the buffer, and
    // zeroing a frame the capture thread is about to overwrite is wasted work.
    // The buffer keeps its capacity, so reusing an image across frames does not
    // allocate at all.
    void allocate(int w, int h)
    {
        width = w > 0 ? w : 0;
        height = h > 0 ? h : 0;
        pixels.resize(size_t(width) * size_t(height));
    }

    // Same buffer, no size. Used on the failure paths of the operations below so
    // that an empty result does not throw away the capacity of a live image.
    void set_empty()
    {
        width = 0;
        height = 0;
    }

    const uint8_t* row(int y) const { return pixels.data() + size_t(y) * size_t(width); }
    uint8_t* row(int y) { return pixels.data() + size_t(y) * size_t(width); }
};

// Non-owning view of a frame delivered by OpenTrack's video backend.
// A stride of zero means "width * channels * channel_size", as documented in
// video/camera.hpp. channel_size is the number of bytes per channel. A non zero
// stride must still hold one packed row; the backend's value is untrusted and is
// checked in valid().
struct ImageView
{
    const uint8_t* data = nullptr;
    int width = 0;
    int height = 0;
    int stride = 0;
    int channels = 0;
    int channel_size = 1;

    int row_bytes() const { return stride != 0 ? stride : width * channels * channel_size; }

    // Non-owning sub-rectangle. Always materializes stride from row_bytes() so
    // cropping a packed frame (stride == 0) preserves the parent row pitch
    // instead of shrinking row_bytes() to the narrower crop width.
    ImageView subview(int x, int y, int sub_width, int sub_height) const
    {
        if (!valid() || x < 0 || y < 0 || sub_width <= 0 || sub_height <= 0
            || x + sub_width > width || y + sub_height > height)
            return {};

        ImageView view = *this;
        const int pitch = row_bytes();
        view.data = data + size_t(y) * size_t(pitch) + size_t(x) * size_t(channels) * size_t(channel_size);
        view.width = sub_width;
        view.height = sub_height;
        view.stride = pitch;
        return view;
    }

    bool valid() const
    {
        if (data == nullptr || width <= 1 || height <= 1 || channels <= 0 || channel_size <= 0) return false;

        // The row stride is part of the geometry contract: zero means packed, and
        // anything else has to reach the end of a packed row. A negative stride
        // walks the rows backwards, and a shorter one runs the last row past the
        // end of the buffer. Refused here so every row read below can size rows
        // from row_bytes() without checking again. The multiplication is done in
        // 64 bits so a nonsense width cannot wrap the test itself.
        if (stride == 0) return true;
        const int64_t packed_row = int64_t(width) * int64_t(channels) * int64_t(channel_size);
        return int64_t(stride) >= packed_row;
    }
};

enum class GrayConversion
{
    Ok = 0,
    EmptyFrame,
    UnsupportedChannelCount,
    UnsupportedChannelSize,
};

const char* describe(GrayConversion result);

// Non-owning view of a GrayImage, for code that takes an ImageView.
ImageView view_of(const GrayImage& image);

// Converts a captured frame to single channel gray. Supported inputs are
// 8 bit gray and 8 bit BGR, which are the formats the OpenTrack video
// backends produce. Anything else is rejected instead of being reinterpreted.
GrayConversion to_gray(const ImageView& source, GrayImage& destination);

// Area averaged downscale (matching OpenCV's INTER_AREA for shrinking) and
// bilinear upscale. Output is allocated by this function.
void resize_area(const ImageView& source, GrayImage& destination, int width, int height);

// Continuous floating-point ROI area filter (shrinking) or bilinear sample
// (upscaling) with border replication for regions extending past the image
// edges. Eliminates integer crop-origin and patch-size quantization jitter.
void resize_area_roi(const ImageView& source, float x0, float y0, float roi_w, float roi_h,
                     GrayImage& destination, int width, int height);

// Area averaged downscale (or bilinear upscale) directly into a caller-owned
// float buffer, applying `pixel * scale + bias` without an intermediate 8-bit
// rounding pass. `destination` must hold at least `width * height` floats.
bool resize_area_to_float(const ImageView& source, float* destination, int width, int height,
                          float scale, float bias);

// Copies an axis aligned rectangle, clamped to the image bounds.
void crop_rect(const ImageView& source, int x, int y, int width, int height, GrayImage& destination);

// Thumbnail: averages a 2x2 block at every `factor`-th pixel. Reads a quarter of
// what area averaging the whole image would, for callers that only need a small
// preview of a full resolution frame.
void decimate_area(const ImageView& source, GrayImage& destination, int factor);

// Largest centered rectangle of the source with the given aspect ratio.
void center_crop_for_aspect(const ImageView& source, int aspect_width, int aspect_height,
                            int& x, int& y, int& width, int& height);

// Intensity below which `percentage` percent of the pixels lie in [0,255].
int intensity_quantile(const ImageView& source, float percentage);

// Matches tracker-neuralnet's normalization: brightness is stretched so the
// bulk of the histogram lies in [-0.5, 0.5].
void normalize_brightness(const ImageView& source, std::vector<float>& destination);

} // namespace ps4_stereo
