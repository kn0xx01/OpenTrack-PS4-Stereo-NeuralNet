#include "image/gray_image.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace ps4_stereo
{
namespace
{
constexpr int bgr_to_gray_b_coeff = 1868;
constexpr int bgr_to_gray_g_coeff = 9617;
constexpr int bgr_to_gray_r_coeff = 4899;
constexpr int bgr_to_gray_shift = 14;

// OpenCV rounds half to even when converting float to 8 bit.
inline uint8_t saturate_u8(double value)
{
    const double clamped = std::clamp(value, 0.0, 255.0);
    return uint8_t(std::nearbyint(clamped));
}

// Same rounding in single precision, for the area filter: it is a conversion
// instruction rather than a call, and the filtering needs no more than float.
inline uint8_t saturate_u8(float value)
{
    return uint8_t(std::nearbyintf(std::clamp(value, 0.f, 255.f)));
}

inline float sample_bilinear(const ImageView& source, float x, float y)
{
    // Border replication, same as cv::getRectSubPix().
    x = std::clamp(x, 0.f, float(source.width - 1));
    y = std::clamp(y, 0.f, float(source.height - 1));

    const int x0 = int(std::floor(x));
    const int y0 = int(std::floor(y));
    const int x1 = std::min(x0 + 1, source.width - 1);
    const int y1 = std::min(y0 + 1, source.height - 1);
    const float fx = x - float(x0);
    const float fy = y - float(y0);

    const uint8_t* row0 = source.data + size_t(y0) * size_t(source.row_bytes());
    const uint8_t* row1 = source.data + size_t(y1) * size_t(source.row_bytes());
    const float a = row0[x0];
    const float b = row0[x1];
    const float c = row1[x0];
    const float d = row1[x1];

    const float top = a + (b - a) * fx;
    const float bottom = c + (d - c) * fx;
    return top + (bottom - top) * fy;
}
} // namespace

const char* describe(GrayConversion result)
{
    switch (result)
    {
    case GrayConversion::Ok: return "ok";
    case GrayConversion::EmptyFrame: return "camera delivered an empty frame";
    case GrayConversion::UnsupportedChannelCount: return "unsupported channel count";
    case GrayConversion::UnsupportedChannelSize: return "unsupported channel size (only 8 bit pixels are supported)";
    }
    return "unknown";
}

ImageView view_of(const GrayImage& image)
{
    ImageView view;
    view.data = image.pixels.data();
    view.width = image.width;
    view.height = image.height;
    view.stride = image.width;
    view.channels = 1;
    view.channel_size = 1;
    return view;
}

GrayConversion to_gray(const ImageView& source, GrayImage& destination)
{
    destination.set_empty();
    if (!source.valid()) return GrayConversion::EmptyFrame;
    if (source.channel_size != 1) return GrayConversion::UnsupportedChannelSize;
    if (source.channels != 1 && source.channels != 3) return GrayConversion::UnsupportedChannelCount;

    destination.allocate(source.width, source.height);

    for (int y = 0; y < source.height; ++y)
    {
        const uint8_t* in = source.data + size_t(y) * size_t(source.row_bytes());
        uint8_t* out = destination.row(y);
        if (source.channels == 1)
        {
            std::copy(in, in + source.width, out);
            continue;
        }
        for (int x = 0; x < source.width; ++x)
        {
            const int b = in[size_t(x) * 3 + 0];
            const int g = in[size_t(x) * 3 + 1];
            const int r = in[size_t(x) * 3 + 2];
            const int sum = b * bgr_to_gray_b_coeff + g * bgr_to_gray_g_coeff + r * bgr_to_gray_r_coeff;
            out[x] = uint8_t((sum + (1 << (bgr_to_gray_shift - 1))) >> bgr_to_gray_shift);
        }
    }
    return GrayConversion::Ok;
}

void decimate_area(const ImageView& source, GrayImage& destination, int factor)
{
    destination.set_empty();
    if (!source.valid() || factor < 1) return;

    const int step = source.channels * source.channel_size;
    const int width = std::max(1, source.width / factor);
    const int height = std::max(1, source.height / factor);
    destination.allocate(width, height);
    if (destination.empty())
    {
        destination.set_empty();
        return;
    }

    // Two by two at every factor-th pixel: half the noise of a plain sample for a
    // quarter of the reads an area average of the whole image needs.
    for (int y = 0; y < height; ++y)
    {
        const int source_y = std::min(y * factor, source.height - 1);
        const int next_y = std::min(source_y + 1, source.height - 1);
        const uint8_t* row0 = source.data + size_t(source_y) * size_t(source.row_bytes());
        const uint8_t* row1 = source.data + size_t(next_y) * size_t(source.row_bytes());
        uint8_t* out = destination.row(y);
        for (int x = 0; x < width; ++x)
        {
            const int source_x = std::min(x * factor, source.width - 1);
            const int next_x = std::min(source_x + 1, source.width - 1);
            const int a = row0[size_t(source_x) * size_t(step)];
            const int b = row0[size_t(next_x) * size_t(step)];
            const int c = row1[size_t(source_x) * size_t(step)];
            const int d = row1[size_t(next_x) * size_t(step)];
            out[x] = uint8_t((a + b + c + d + 2) >> 2);
        }
    }
}

void resize_area(const ImageView& source, GrayImage& destination, int width, int height)
{
    destination.set_empty();
    if (!source.valid() || width <= 0 || height <= 0) return;
    destination.allocate(width, height);

    const double scale_x = double(source.width) / double(width);
    const double scale_y = double(source.height) / double(height);
    const bool shrink = width <= source.width && height <= source.height;

    if (!shrink)
    {
        for (int y = 0; y < height; ++y)
        {
            const float sy = float((y + 0.5) * double(source.height) / double(height) - 0.5);
            uint8_t* out = destination.row(y);
            for (int x = 0; x < width; ++x)
            {
                const float sx = float((x + 0.5) * double(source.width) / double(width) - 0.5);
                out[x] = saturate_u8(sample_bilinear(source, sx, sy));
            }
        }
        return;
    }

    // Shrinking. Every destination column covers the same source span with the
    // same overlap weights whatever the row, so those are worked out once, and
    // so is the reciprocal of each column's weight. Dividing every destination
    // pixel by the accumulated weight cost more than the filtering around it.
    // The source is 8 bit, so float carries the sums exactly enough.
    struct Column
    {
        int begin;
        int count;
        float inv_weight;
        size_t offset;
    };

    // The capture thread resizes eyes every frame; keeping both the scratch
    // buffers and the computed column weights alive across calls avoids
    // reallocations and repeated floor/ceil weight setup when dimensions repeat.
    struct AreaCache
    {
        int src_width = 0;
        int src_height = 0;
        int dst_width = 0;
        int dst_height = 0;
        std::vector<Column> columns;
        std::vector<float> weights;
        std::vector<float> accumulated;

        void prepare(int sw, int sh, int dw, int dh)
        {
            if (src_width == sw && src_height == sh && dst_width == dw && dst_height == dh
                && columns.size() == size_t(dw))
                return;

            src_width = sw;
            src_height = sh;
            dst_width = dw;
            dst_height = dh;

            const double scale_x = double(sw) / double(dw);
            columns.resize(size_t(dw));
            weights.clear();
            weights.reserve(size_t(dw) * (size_t(std::ceil(scale_x)) + 1));

            for (int x = 0; x < dw; ++x)
            {
                const double sx0 = x * scale_x;
                const double sx1 = (x + 1) * scale_x;
                Column column{ int(std::floor(sx0)), 0, 0.f, weights.size() };
                column.count = std::min(int(std::ceil(sx1)), sw) - column.begin;

                float weight = 0.f;
                for (int sx = column.begin; sx < column.begin + column.count; ++sx)
                {
                    const float wx = float(std::min(sx1, double(sx + 1)) - std::max(sx0, double(sx)));
                    weights.push_back(wx);
                    weight += wx;
                }
                column.inv_weight = weight > 0.f ? 1.f / weight : 0.f;
                columns[size_t(x)] = column;
            }
            accumulated.resize(size_t(dw));
        }
    };

    static thread_local AreaCache cache;
    cache.prepare(source.width, source.height, width, height);

    const Column* cols = cache.columns.data();
    const float* all_weights = cache.weights.data();
    float* acc = cache.accumulated.data();

    for (int y = 0; y < height; ++y)
    {
        const double sy0 = y * scale_y;
        const double sy1 = (y + 1) * scale_y;
        const int iy0 = int(std::floor(sy0));
        const int iy1 = std::min(int(std::ceil(sy1)), source.height);

        std::fill(acc, acc + width, 0.f);
        float total_weight = 0.f;

        for (int sy = iy0; sy < iy1; ++sy)
        {
            const float wy = float(std::min(sy1, double(sy + 1)) - std::max(sy0, double(sy)));
            if (wy <= 0.f) continue;
            total_weight += wy;

            const uint8_t* row = source.data + size_t(sy) * size_t(source.row_bytes());
            for (int x = 0; x < width; ++x)
            {
                const Column& column = cols[x];
                const float* column_weights = all_weights + column.offset;
                float sum = 0.f;
                if (column.count == 2)
                    sum = column_weights[0] * float(row[column.begin])
                        + column_weights[1] * float(row[column.begin + 1]);
                else
                    for (int k = 0; k < column.count; ++k)
                        sum += column_weights[k] * float(row[column.begin + k]);
                acc[x] += wy * sum;
            }
        }

        uint8_t* out = destination.row(y);
        const float inv_total = total_weight > 0.f ? 1.f / total_weight : 0.f;
        for (int x = 0; x < width; ++x)
            out[x] = saturate_u8(acc[x] * inv_total * cols[x].inv_weight);
    }
}

void resize_area_roi(const ImageView& source, float x0, float y0, float roi_w, float roi_h,
                     GrayImage& destination, int width, int height)
{
    destination.set_empty();
    if (!source.valid() || source.channels != 1 || !(roi_w > 0.f) || !(roi_h > 0.f) || width <= 0 || height <= 0)
        return;

    destination.allocate(width, height);

    const double scale_x = double(roi_w) / double(width);
    const double scale_y = double(roi_h) / double(height);
    const bool shrink = double(width) <= double(roi_w) && double(height) <= double(roi_h);

    if (!shrink)
    {
        for (int y = 0; y < height; ++y)
        {
            const float sy = float(double(y0) + (double(y) + 0.5) * scale_y - 0.5);
            uint8_t* out = destination.row(y);
            for (int x = 0; x < width; ++x)
            {
                const float sx = float(double(x0) + (double(x) + 0.5) * scale_x - 0.5);
                out[x] = saturate_u8(sample_bilinear(source, sx, sy));
            }
        }
        return;
    }

    struct Column
    {
        int begin;
        int count;
        float inv_weight;
        size_t offset;
    };

    static thread_local std::vector<Column> columns;
    static thread_local std::vector<int> src_indices;
    static thread_local std::vector<float> weights;
    static thread_local std::vector<float> accumulated;

    columns.resize(size_t(width));
    weights.clear();
    const size_t approx = size_t(width) * (size_t(std::ceil(scale_x)) + 2);
    weights.reserve(approx);

    const int max_x = source.width - 1;
    const int max_y = source.height - 1;
    const bool interior_x = x0 >= 0.f && (double(x0) + double(roi_w)) <= double(source.width);
    if (!interior_x)
    {
        src_indices.clear();
        src_indices.reserve(approx);
    }

    for (int x = 0; x < width; ++x)
    {
        const double sx0 = double(x0) + double(x) * scale_x;
        const double sx1 = double(x0) + double(x + 1) * scale_x;
        const int ix0 = int(std::floor(sx0));
        const int ix1 = std::max(ix0 + 1, int(std::ceil(sx1)));

        const int clamped_begin = std::clamp(ix0, 0, max_x);
        const int clamped_end = interior_x ? std::min(ix1, source.width) : ix1;
        Column col{ clamped_begin, std::max(1, clamped_end - (interior_x ? clamped_begin : ix0)), 0.f, weights.size() };
        float weight = 0.f;
        if (interior_x)
        {
            for (int ix = clamped_begin; ix < clamped_begin + col.count; ++ix)
            {
                const float wx = float(std::min(sx1, double(ix + 1)) - std::max(sx0, double(ix)));
                weights.push_back(wx);
                weight += wx;
            }
        }
        else
        {
            for (int ix = ix0; ix < ix1; ++ix)
            {
                const float wx = float(std::min(sx1, double(ix + 1)) - std::max(sx0, double(ix)));
                src_indices.push_back(std::clamp(ix, 0, max_x));
                weights.push_back(wx);
                weight += wx;
            }
        }
        col.inv_weight = weight > 0.f ? 1.f / weight : 0.f;
        columns[size_t(x)] = col;
    }

    accumulated.resize(size_t(width));
    const Column* cols = columns.data();
    const int* all_indices = interior_x ? nullptr : src_indices.data();
    const float* all_weights = weights.data();
    float* acc = accumulated.data();
    const size_t row_stride = size_t(source.row_bytes());

    for (int y = 0; y < height; ++y)
    {
        const double sy0 = double(y0) + double(y) * scale_y;
        const double sy1 = double(y0) + double(y + 1) * scale_y;
        const int iy0 = int(std::floor(sy0));
        const int iy1 = std::max(iy0 + 1, int(std::ceil(sy1)));

        std::fill(acc, acc + width, 0.f);
        float total_weight = 0.f;

        for (int iy = iy0; iy < iy1; ++iy)
        {
            const float wy = float(std::min(sy1, double(iy + 1)) - std::max(sy0, double(iy)));
            if (wy <= 0.f) continue;
            total_weight += wy;

            const int sy = std::clamp(iy, 0, max_y);
            const uint8_t* row = source.data + size_t(sy) * row_stride;
            if (interior_x)
            {
                for (int x = 0; x < width; ++x)
                {
                    const Column& col = cols[x];
                    const float* w = all_weights + col.offset;
                    float sum = 0.f;
                    if (col.count == 2)
                        sum = w[0] * float(row[col.begin]) + w[1] * float(row[col.begin + 1]);
                    else
                        for (int k = 0; k < col.count; ++k)
                            sum += w[k] * float(row[col.begin + k]);
                    acc[x] += wy * sum;
                }
            }
            else
            {
                for (int x = 0; x < width; ++x)
                {
                    const Column& col = cols[x];
                    const int* idx = all_indices + col.offset;
                    const float* w = all_weights + col.offset;
                    float sum = 0.f;
                    for (int k = 0; k < col.count; ++k)
                        sum += w[k] * float(row[idx[k]]);
                    acc[x] += wy * sum;
                }
            }
        }

        uint8_t* out = destination.row(y);
        const float inv_total = total_weight > 0.f ? 1.f / total_weight : 0.f;
        for (int x = 0; x < width; ++x)
            out[x] = saturate_u8(acc[x] * inv_total * cols[x].inv_weight);
    }
}

bool resize_area_to_float(const ImageView& source, float* destination, int width, int height,
                          float scale, float bias)
{
    if (!source.valid() || !destination || width <= 0 || height <= 0) return false;

    const double scale_x = double(source.width) / double(width);
    const double scale_y = double(source.height) / double(height);
    const bool shrink = width <= source.width && height <= source.height;

    if (!shrink)
    {
        for (int y = 0; y < height; ++y)
        {
            const float sy = float((y + 0.5) * double(source.height) / double(height) - 0.5);
            float* out = destination + size_t(y) * size_t(width);
            for (int x = 0; x < width; ++x)
            {
                const float sx = float((x + 0.5) * double(source.width) / double(width) - 0.5);
                out[x] = sample_bilinear(source, sx, sy) * scale + bias;
            }
        }
        return true;
    }

    struct Column
    {
        int begin;
        int count;
        float inv_weight;
        size_t offset;
    };

    static thread_local int cached_sw = 0, cached_sh = 0, cached_dw = 0, cached_dh = 0;
    static thread_local std::vector<Column> columns;
    static thread_local std::vector<float> weights;
    static thread_local std::vector<float> accumulated;

    if (cached_sw != source.width || cached_sh != source.height || cached_dw != width || cached_dh != height
        || columns.size() != size_t(width))
    {
        cached_sw = source.width;
        cached_sh = source.height;
        cached_dw = width;
        cached_dh = height;
        columns.resize(size_t(width));
        weights.clear();
        weights.reserve(size_t(width) * (size_t(std::ceil(scale_x)) + 1));

        for (int x = 0; x < width; ++x)
        {
            const double sx0 = x * scale_x;
            const double sx1 = (x + 1) * scale_x;
            Column column{ int(std::floor(sx0)), 0, 0.f, weights.size() };
            column.count = std::min(int(std::ceil(sx1)), source.width) - column.begin;

            float weight = 0.f;
            for (int sx = column.begin; sx < column.begin + column.count; ++sx)
            {
                const float wx = float(std::min(sx1, double(sx + 1)) - std::max(sx0, double(sx)));
                weights.push_back(wx);
                weight += wx;
            }
            column.inv_weight = weight > 0.f ? 1.f / weight : 0.f;
            columns[size_t(x)] = column;
        }
        accumulated.resize(size_t(width));
    }

    const Column* cols = columns.data();
    const float* all_weights = weights.data();
    float* acc = accumulated.data();

    for (int y = 0; y < height; ++y)
    {
        const double sy0 = y * scale_y;
        const double sy1 = (y + 1) * scale_y;
        const int iy0 = int(std::floor(sy0));
        const int iy1 = std::min(int(std::ceil(sy1)), source.height);

        std::fill(acc, acc + width, 0.f);
        float total_weight = 0.f;

        for (int sy = iy0; sy < iy1; ++sy)
        {
            const float wy = float(std::min(sy1, double(sy + 1)) - std::max(sy0, double(sy)));
            if (wy <= 0.f) continue;
            total_weight += wy;

            const uint8_t* row = source.data + size_t(sy) * size_t(source.row_bytes());
            for (int x = 0; x < width; ++x)
            {
                const Column& column = cols[x];
                const float* column_weights = all_weights + column.offset;
                float sum = 0.f;
                if (column.count == 2)
                    sum = column_weights[0] * float(row[column.begin])
                        + column_weights[1] * float(row[column.begin + 1]);
                else
                    for (int k = 0; k < column.count; ++k)
                        sum += column_weights[k] * float(row[column.begin + k]);
                acc[x] += wy * sum;
            }
        }

        float* out = destination + size_t(y) * size_t(width);
        const float inv_total_scale = (total_weight > 0.f ? 1.f / total_weight : 0.f) * scale;
        for (int x = 0; x < width; ++x)
            out[x] = acc[x] * inv_total_scale * cols[x].inv_weight + bias;
    }
    return true;
}

void crop_rect(const ImageView& source, int x, int y, int width, int height, GrayImage& destination)
{
    destination.set_empty();
    if (!source.valid() || width <= 0 || height <= 0) return;

    const int x0 = std::clamp(x, 0, source.width - 1);
    const int y0 = std::clamp(y, 0, source.height - 1);
    const int x1 = std::clamp(x + width, x0 + 1, source.width);
    const int y1 = std::clamp(y + height, y0 + 1, source.height);
    destination.allocate(x1 - x0, y1 - y0);

    for (int row = y0; row < y1; ++row)
    {
        const uint8_t* in = source.data + size_t(row) * size_t(source.row_bytes()) + size_t(x0);
        std::copy(in, in + (x1 - x0), destination.row(row - y0));
    }
}

void center_crop_for_aspect(const ImageView& source, int aspect_width, int aspect_height,
                            int& x, int& y, int& width, int& height)
{
    x = 0;
    y = 0;
    width = std::max(source.width, 1);
    height = std::max(source.height, 1);
    if (aspect_width <= 0 || aspect_height <= 0) return;

    if (width * aspect_height > height * aspect_width)
    {
        // Too wide: keep the full height and crop the width to match.
        const int cropped = std::max(aspect_width, height * aspect_width / aspect_height);
        x = (width - cropped) / 2;
        width = cropped;
    }
    else
    {
        // Too tall: keep the full width and crop the height to match.
        const int cropped = std::max(aspect_height, width * aspect_height / aspect_width);
        y = (height - cropped) / 2;
        height = cropped;
    }
}

int intensity_quantile(const ImageView& source, float percentage)
{
    if (!source.valid() || source.channels != 1) return 0;

    int histogram[256] = {};
    for (int y = 0; y < source.height; ++y)
    {
        const uint8_t* row = source.data + size_t(y) * size_t(source.row_bytes());
        for (int x = 0; x < source.width; ++x)
            ++histogram[row[x]];
    }

    const int total = source.width * source.height;
    const int quantile = int(float(total) * percentage * 0.01f);
    int accumulated = 0;
    for (int level = 0; level < 256; ++level)
    {
        accumulated += histogram[level];
        if (accumulated > quantile) return level;
    }
    return 255;
}

void normalize_brightness(const ImageView& source, std::vector<float>& destination)
{
    destination.clear();
    if (!source.valid() || source.channels != 1) return;

    constexpr float percentage = 90.f;
    // The gain below is derived from a histogram quantile, which moves by a level
    // or two from frame to frame in dim light. Left alone, that rescales the whole
    // patch slightly differently every frame, and the network answers slightly
    // differently because of it. A step of eight levels is under a third of a
    // percent of range, so the gain is steady while the picture is.
    constexpr int gain_quantum = 8;
    const int brightness = intensity_quantile(source, percentage) / gain_quantum * gain_quantum;
    const double alpha = brightness < 127
        ? double(percentage / 100.f * 0.5f) / double(std::max(5, brightness))
        : 1. / 255.;
    constexpr double beta = -0.5;

    destination.resize(size_t(source.width) * size_t(source.height));
    for (int y = 0; y < source.height; ++y)
    {
        const uint8_t* row = source.data + size_t(y) * size_t(source.row_bytes());
        float* out = destination.data() + size_t(y) * size_t(source.width);
        for (int x = 0; x < source.width; ++x)
            out[x] = float(double(row[x]) * alpha + beta);
    }
}

} // namespace ps4_stereo
