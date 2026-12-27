#include "neuralnet/head_models.hpp"

#include "neuralnet/onnx_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace ps4_stereo
{
namespace
{
const ORTCHAR_T* ort_path(const std::string& path, std::wstring& storage)
{
#ifdef _WIN32
    const int length = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), int(path.size()), nullptr, 0);
    storage.assign(size_t(length), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), int(path.size()), storage.data(), length);
    return storage.c_str();
#else
    storage.assign(path.begin(), path.end());
    return storage.c_str();
#endif
}

float sigmoid(float x)
{
    return 1.f / (1.f + std::exp(-x));
}

// Session options that only help: an unknown key is not an error, older
// runtimes simply do not know every knob.
void try_session_option(const OrtApi* ort, OrtSessionOptions* options, const char* key, const char* value)
{
    if (OrtStatus* status = ort->AddSessionConfigEntry(options, key, value)) ort->ReleaseStatus(status);
}

std::string free_owned(const OrtApi* ort, OrtAllocator* allocator, char* owned)
{
    std::string result = owned ? owned : "";
    if (owned && allocator && allocator->Free) allocator->Free(allocator, owned);
    (void)ort;
    return result;
}

// Owns an ONNX Runtime session together with the tensors that borrow the model
// input and output buffers.
struct Model
{
    OrtSession* session = nullptr;
    OrtMemoryInfo* memory_info = nullptr;

    std::vector<std::string> input_names;
    std::vector<std::string> output_names;
    std::vector<const char*> input_c_names;
    std::vector<const char*> output_c_names;

    std::vector<float> input;
    std::vector<int64_t> input_shape;

    std::vector<std::vector<float>> output_buffers;
    std::vector<std::vector<int64_t>> output_shapes;
    std::vector<OrtValue*> output_values;

    OrtValue* input_value = nullptr;

    ~Model() { release(); }

    void release()
    {
        const OrtApi* ort = onnx::api();
        if (!ort) return;

        if (input_value) ort->ReleaseValue(input_value);
        input_value = nullptr;
        for (OrtValue* value : output_values)
            if (value) ort->ReleaseValue(value);
        output_values.clear();
        if (memory_info) ort->ReleaseMemoryInfo(memory_info);
        memory_info = nullptr;
        if (session) ort->ReleaseSession(session);
        session = nullptr;
    }

    int output_index(const std::string& name) const
    {
        for (size_t i = 0; i < output_names.size(); ++i)
            if (output_names[i] == name) return int(i);
        return -1;
    }

    std::vector<int64_t> output_shape(const std::string& name) const
    {
        const int index = output_index(name);
        return index < 0 ? std::vector<int64_t>{} : output_shapes[size_t(index)];
    }

    const float* output(const std::string& name) const
    {
        const int index = output_index(name);
        return index < 0 ? nullptr : output_buffers[size_t(index)].data();
    }

    bool create(const std::string& path, int threads, std::string& error)
    {
        const OrtApi* ort = onnx::api();
        if (!ort)
        {
            error = "ONNX Runtime is not available.";
            return false;
        }

        try
        {
            OrtSessionOptions* options = nullptr;
            onnx::throw_on_error(ort->CreateSessionOptions(&options), "could not create session options");

            try
            {
                const int thread_count = std::clamp(threads, 1, 16);
                onnx::throw_on_error(ort->SetIntraOpNumThreads(options, thread_count), "could not set thread count");
                onnx::throw_on_error(ort->SetSessionGraphOptimizationLevel(options, ORT_ENABLE_ALL),
                                     "could not set the optimisation level");

                // Idle worker threads spin between frames looking for work, which
                // shows up as permanent CPU use at sixty frames a second. Two
                // small models do not benefit enough from the spin to pay for it.
                try_session_option(ort, options, "session.intra_op.allow_spinning", "0");
                try_session_option(ort, options, "session.inter_op.allow_spinning", "0");

                std::wstring wide_path;
                onnx::throw_on_error(ort->CreateSession(onnx::environment(), ort_path(path, wide_path), options, &session),
                                     ("could not open model " + path).c_str());
            }
            catch (...)
            {
                ort->ReleaseSessionOptions(options);
                throw;
            }
            ort->ReleaseSessionOptions(options);

            ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memory_info);

            OrtAllocator* allocator = nullptr;
            onnx::throw_on_error(ort->GetAllocatorWithDefaultOptions(&allocator), "no default allocator");

            size_t input_count = 0;
            onnx::throw_on_error(ort->SessionGetInputCount(session, &input_count), "could not query model inputs");
            if (input_count < 1) throw std::runtime_error("model has no inputs");

            for (size_t i = 0; i < input_count; ++i)
            {
                char* name = nullptr;
                onnx::throw_on_error(ort->SessionGetInputName(session, i, allocator, &name), "could not read input name");
                input_names.push_back(free_owned(ort, allocator, name));
            }

            OrtTypeInfo* input_type = nullptr;
            onnx::throw_on_error(ort->SessionGetInputTypeInfo(session, 0, &input_type), "could not query input type");
            const OrtTensorTypeAndShapeInfo* tensor_info = nullptr;
            onnx::throw_on_error(ort->CastTypeInfoToTensorInfo(input_type, &tensor_info), "model input is not a tensor");

            size_t rank = 0;
            onnx::throw_on_error(ort->GetDimensionsCount(tensor_info, &rank), "could not query input rank");
            if (rank != 4) throw std::runtime_error("model input is not a BCHW image tensor");
            input_shape.assign(rank, 0);
            onnx::throw_on_error(ort->GetDimensions(tensor_info, input_shape.data(), rank), "could not query input shape");
            ort->ReleaseTypeInfo(input_type);

            for (int64_t dim : input_shape)
                if (dim <= 0) throw std::runtime_error("model input has a dynamic dimension");

            size_t input_elements = 1;
            for (int64_t dim : input_shape) input_elements *= size_t(dim);
            input.assign(input_elements, 0.f);

            size_t output_count = 0;
            onnx::throw_on_error(ort->SessionGetOutputCount(session, &output_count), "could not query model outputs");
            if (output_count < 1) throw std::runtime_error("model has no outputs");

            output_buffers.resize(output_count);
            output_shapes.resize(output_count);
            output_values.assign(output_count, nullptr);

            for (size_t i = 0; i < output_count; ++i)
            {
                char* name = nullptr;
                onnx::throw_on_error(ort->SessionGetOutputName(session, i, allocator, &name), "could not read output name");
                output_names.push_back(free_owned(ort, allocator, name));

                OrtTypeInfo* output_type = nullptr;
                onnx::throw_on_error(ort->SessionGetOutputTypeInfo(session, i, &output_type),
                                     "could not query output type");
                const OrtTensorTypeAndShapeInfo* output_tensor = nullptr;
                onnx::throw_on_error(ort->CastTypeInfoToTensorInfo(output_type, &output_tensor),
                                     "model output is not a tensor");

                ONNXTensorElementDataType element_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
                onnx::throw_on_error(ort->GetTensorElementType(output_tensor, &element_type), "could not query output type");
                if (element_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
                    throw std::runtime_error("model output '" + output_names.back() + "' is not float32");

                size_t output_rank = 0;
                onnx::throw_on_error(ort->GetDimensionsCount(output_tensor, &output_rank), "could not query output rank");
                std::vector<int64_t> shape(output_rank, 0);
                onnx::throw_on_error(ort->GetDimensions(output_tensor, shape.data(), output_rank),
                                     "could not query output shape");

                size_t elements = 1;
                for (int64_t dim : shape)
                {
                    if (dim <= 0) throw std::runtime_error("model output has a dynamic dimension");
                    elements *= size_t(dim);
                }

                output_shapes[i] = shape;
                output_buffers[i].assign(elements, 0.f);
                ort->ReleaseTypeInfo(output_type);
            }

            for (size_t i = 0; i < input_names.size(); ++i)
                input_c_names.push_back(input_names[i].c_str());
            for (size_t i = 0; i < output_names.size(); ++i)
                output_c_names.push_back(output_names[i].c_str());

            onnx::throw_on_error(ort->CreateTensorWithDataAsOrtValue(memory_info, input.data(),
                                                                    input.size() * sizeof(float), input_shape.data(),
                                                                    input_shape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                                                    &input_value),
                                 "could not create the input tensor");

            for (size_t i = 0; i < output_buffers.size(); ++i)
            {
                onnx::throw_on_error(ort->CreateTensorWithDataAsOrtValue(
                                         memory_info, output_buffers[i].data(), output_buffers[i].size() * sizeof(float),
                                         output_shapes[i].data(), output_shapes[i].size(),
                                         ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &output_values[i]),
                                     "could not create an output tensor");
            }
        }
        catch (const std::exception& e)
        {
            error = e.what();
            release();
            return false;
        }
        return true;
    }

    void run()
    {
        onnx::throw_on_error(onnx::api()->Run(session, nullptr, input_c_names.data(), &input_value, 1,
                                              output_c_names.data(), output_values.size(), output_values.data()),
                             "model inference failed");
    }
};

int model_version_of(OrtSession* session)
{
    const OrtApi* ort = onnx::api();
    if (!ort) return 1;

    OrtModelMetadata* metadata = nullptr;
    int64_t version = 0;
    if (ort->SessionGetModelMetadata(session, &metadata) != nullptr || !metadata) return 1;
    const OrtStatus* status = ort->ModelMetadataGetVersion(metadata, &version);
    if (status) ort->ReleaseStatus(const_cast<OrtStatus*>(status));
    ort->ReleaseModelMetadata(metadata);

    // Older exports left the metadata version unset, which reads back as a huge
    // value. Anything outside the known range is treated as the first format.
    if (version <= 0 || version > 4) return 1;
    return int(version);
}
} // namespace

struct HeadLocalizer::Impl
{
    Model model;
    GrayImage scaled;
    std::string input_name;
};

HeadLocalizer::HeadLocalizer() = default;
HeadLocalizer::~HeadLocalizer() = default;

bool HeadLocalizer::load(const std::string& model_path, int threads, std::string& error)
{
    impl_ = std::make_unique<Impl>();
    if (!impl_->model.create(model_path, threads, error))
    {
        impl_.reset();
        return false;
    }
    impl_->input_name = impl_->model.input_names.front();
    if (impl_->model.output_index("logit_box") < 0)
    {
        error = "the localizer model does not provide the expected 'logit_box' output.";
        impl_.reset();
        return false;
    }
    return true;
}

bool HeadLocalizer::loaded() const
{
    return impl_ != nullptr;
}

bool HeadLocalizer::run(const ImageView& image, float& score, BoundingBoxF& box, std::string& error)
{
    score = 0.f;
    box = {};
    if (!impl_) return false;
    if (!image.valid()) return false;

    const std::vector<int64_t>& shape = impl_->model.input_shape;
    const int input_width = int(shape[3]);
    const int input_height = int(shape[2]);
    if (input_width <= 0 || input_height <= 0) return false;

    const size_t count = size_t(input_width) * size_t(input_height);
    if (impl_->model.input.size() != count) return false;
    if (!resize_area_to_float(image, impl_->model.input.data(), input_width, input_height, 1.f / 255.f, -0.5f))
    {
        error = "could not scale the eye image for the localizer.";
        return false;
    }

    try
    {
        impl_->model.run();
    }
    catch (const std::exception& e)
    {
        error = e.what();
        return false;
    }

    const float* result = impl_->model.output("logit_box");
    if (!result) return false;

    const auto unnormalize = [](float value, int extent) { return 0.5f * (value + 1.f) * float(extent); };
    const float x0 = unnormalize(result[1], image.width);
    const float y0 = unnormalize(result[2], image.height);
    const float x1 = unnormalize(result[3], image.width);
    const float y1 = unnormalize(result[4], image.height);

    score = sigmoid(result[0]);
    box = { x0, y0, x1 - x0, y1 - y0 };
    return true;
}

struct HeadPoseEstimator::Impl
{
    Model model;
    GrayImage patch;
    GrayImage scaled;
    int version = 1;
    // Temporally smoothed 90th-percentile patch brightness. Replaces the coarse
    // 8-level staircase quantization so pitching up toward overhead/screen light
    // never causes discrete ~8-10% brightness gain steps.
    float smoothed_brightness = -1.f;
};

HeadPoseEstimator::HeadPoseEstimator() = default;
HeadPoseEstimator::~HeadPoseEstimator() = default;

bool HeadPoseEstimator::load(const std::string& model_path, int threads, std::string& error)
{
    impl_ = std::make_unique<Impl>();
    if (!impl_->model.create(model_path, threads, error))
    {
        impl_.reset();
        return false;
    }

    impl_->version = model_version_of(impl_->model.session);

    if (impl_->model.output_index("pos_size") < 0 || impl_->model.output_index("quat") < 0
        || impl_->model.output_index("box") < 0)
    {
        error = "the pose model is missing one of the 'pos_size', 'quat' or 'box' outputs.";
        impl_.reset();
        return false;
    }
    return true;
}

bool HeadPoseEstimator::loaded() const
{
    return impl_ != nullptr;
}

int HeadPoseEstimator::model_version() const
{
    return impl_ ? impl_->version : 0;
}

bool HeadPoseEstimator::run(const ImageView& image, const BoundingBoxF& box, EyeObservation& observation,
                            std::string& error)
{
    observation = {};
    if (!impl_) return false;
    if (!image.valid() || box.empty()) return false;

    const std::vector<int64_t>& shape = impl_->model.input_shape;
    const int input_width = int(shape[3]);
    const int input_height = int(shape[2]);
    if (input_width <= 0 || input_height <= 0) return false;

    // Square patch around the detected head, slightly enlarged like
    // tracker-neuralnet does before feeding the pose network.
    const int patch_size = int(std::max(box.width, box.height) * 1.05f);
    if (patch_size < 8) return false;

    const float center_x = std::clamp(box.center_x(), 0.f, float(image.width));
    const float center_y = std::clamp(box.center_y(), 0.f, float(image.height));

    // The patch is reduced to the model input anyway, so sampling it at working
    // resolution and scaling afterwards is a second pass over the same pixels.
    // An axis aligned region feeds the area filter straight away; rounding the
    // origin moves the patch by at most half a working pixel, which is a fifth of
    // an input pixel.
    const int origin_x = int(std::lround(center_x - 0.5f * float(patch_size)));
    const int origin_y = int(std::lround(center_y - 0.5f * float(patch_size)));

    ImageView region = image;
    if (origin_x >= 0 && origin_y >= 0 && origin_x + patch_size <= image.width
        && origin_y + patch_size <= image.height)
    {
        region.data = image.data + size_t(origin_y) * size_t(image.row_bytes())
            + size_t(origin_x) * size_t(image.channels) * size_t(image.channel_size);
        region.width = patch_size;
        region.height = patch_size;
        region.stride = image.row_bytes();
    }
    else
    {
        // Border-replicated square patch: clamping the rectangle size would
        // distort aspect ratio and shift the head centre when pitching up near
        // the top of the frame.
        impl_->patch.allocate(patch_size, patch_size);
        if (impl_->patch.empty()) return false;
        const int row_bytes = image.row_bytes();
        const int max_x = image.width - 1;
        const int max_y = image.height - 1;
        for (int py = 0; py < patch_size; ++py)
        {
            const int sy = std::clamp(origin_y + py, 0, max_y);
            const uint8_t* src_row = image.data + size_t(sy) * size_t(row_bytes);
            uint8_t* dst_row = impl_->patch.row(py);
            for (int px = 0; px < patch_size; ++px)
            {
                const int sx = std::clamp(origin_x + px, 0, max_x);
                dst_row[px] = src_row[sx];
            }
        }
        region = view_of(impl_->patch);
    }

    resize_area(region, impl_->scaled, input_width, input_height);
    if (impl_->scaled.empty()) return false;

    if (size_t(input_width) * size_t(input_height) != impl_->model.input.size())
    {
        error = "the pose model input size does not match the patch size.";
        return false;
    }

    // Continuous, temporally smoothed brightness normalization: eliminates both
    // dim-light frame jitter and the discrete 8-level gain jumps when pitching
    // up toward a light source.
    const float measured_brightness = float(intensity_quantile(view_of(impl_->scaled), 90.f));
    if (impl_->smoothed_brightness < 0.f)
        impl_->smoothed_brightness = measured_brightness;
    else
        impl_->smoothed_brightness += 0.12f * (measured_brightness - impl_->smoothed_brightness);

    // Continuous cap at 1/255 (meets 0.45 / brightness smoothly at 114.75).
    const float alpha = std::min(1.f / 255.f, 0.45f / std::max(5.f, impl_->smoothed_brightness));
    const uint8_t* scaled_pixels = impl_->scaled.pixels.data();
    float* dst = impl_->model.input.data();
    const size_t pixel_count = size_t(input_width) * size_t(input_height);
    for (size_t i = 0; i < pixel_count; ++i)
        dst[i] = float(scaled_pixels[i]) * alpha - 0.5f;

    try
    {
        impl_->model.run();
    }
    catch (const std::exception& e)
    {
        error = e.what();
        return false;
    }

    const float* pos_size = impl_->model.output("pos_size");
    const float* quat = impl_->model.output("quat");
    const float* box_out = impl_->model.output("box");
    if (!pos_size || !quat || !box_out) return false;

    const float half_patch = 0.5f * float(patch_size);
    const float scale = half_patch;

    observation.center_x = center_x + scale * pos_size[0];
    observation.center_y = center_y + scale * pos_size[1];
    observation.half_size_pixels = scale * pos_size[2];

    // The model stores quaternions as (x, y, z, w).
    observation.rotation_image = quat_normalized({ quat[3], quat[0], quat[1], quat[2] });
    if (impl_->version < 2)
    {
        // Models before version 2 used the opposite rotation convention.
        observation.rotation_image = image_to_network(observation.rotation_image);
    }

    observation.box.x = center_x + scale * box_out[0];
    observation.box.y = center_y + scale * box_out[1];
    observation.box.width = scale * (box_out[2] - box_out[0]);
    observation.box.height = scale * (box_out[3] - box_out[1]);
    observation.valid = std::isfinite(observation.center_x) && std::isfinite(observation.center_y)
        && std::isfinite(observation.half_size_pixels) && observation.half_size_pixels > 0.f;
    return observation.valid;
}

} // namespace ps4_stereo
