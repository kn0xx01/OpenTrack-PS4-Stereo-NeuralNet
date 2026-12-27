#include "neuralnet/onnx_runtime.hpp"

#include <stdexcept>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace ps4_stereo::onnx
{
namespace
{
const OrtApi* g_api = nullptr;
const OrtApiBase* g_base = nullptr;
OrtEnv* g_env = nullptr;
std::string g_version;

#ifdef _WIN32
using get_api_base_fn = const OrtApiBase*(ORT_API_CALL*)(void);

std::wstring widen(const std::string& text)
{
    if (text.empty()) return {};
    const int length = MultiByteToWideChar(CP_UTF8, 0, text.c_str(), int(text.size()), nullptr, 0);
    std::wstring wide(size_t(length), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.c_str(), int(text.size()), wide.data(), length);
    return wide;
}

HMODULE load_library(const std::string& modules_directory)
{
    if (!modules_directory.empty())
    {
        std::string base = modules_directory;
        if (base.back() != '\\' && base.back() != '/') base += '\\';

        // The DLL sits either next to the plugin or one directory up when the
        // caller was given a subdirectory such as "modules/models".
        const std::string candidates[] = { base + "onnxruntime.dll", base + "..\\onnxruntime.dll" };
        for (const std::string& candidate : candidates)
            if (HMODULE handle = LoadLibraryW(widen(candidate).c_str()))
                return handle;
    }
    return LoadLibraryW(L"onnxruntime.dll");
}
#endif
} // namespace

bool available()
{
    return g_api != nullptr;
}

const OrtApi* api()
{
    return g_api;
}

std::string version_string()
{
    return g_version;
}

void throw_on_error(OrtStatus* status, const char* what)
{
    if (!status) return;
    std::string message = what;
    if (g_api)
    {
        const char* text = g_api->GetErrorMessage(status);
        if (text) message += std::string(": ") + text;
        g_api->ReleaseStatus(status);
    }
    throw std::runtime_error(message);
}

OrtEnv* environment()
{
    if (g_env || !g_api) return g_env;
    OrtStatus* status = g_api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "ps4-stereo-tracker", &g_env);
    if (status)
    {
        const char* text = g_api->GetErrorMessage(status);
        std::string message = text ? text : "could not create the ONNX Runtime environment";
        g_api->ReleaseStatus(status);
        g_env = nullptr;
        throw std::runtime_error(message);
    }
    return g_env;
}

bool load(const std::string& modules_directory, std::string& error)
{
    if (g_api) return true;

#ifdef _WIN32
    HMODULE module = load_library(modules_directory);
    if (!module)
    {
        error = "onnxruntime.dll could not be loaded. It ships with OpenTrack in the modules "
                "directory; place the plugin there as well.";
        return false;
    }

    auto get_api_base = reinterpret_cast<get_api_base_fn>(
        reinterpret_cast<void*>(GetProcAddress(module, "OrtGetApiBase")));
    if (!get_api_base)
    {
        error = "onnxruntime.dll does not export OrtGetApiBase.";
        return false;
    }

    g_base = get_api_base();
    if (!g_base)
    {
        error = "ONNX Runtime returned no API table.";
        return false;
    }
    if (const char* version = g_base->GetVersionString())
        g_version = version;

    g_api = g_base->GetApi(ORT_API_VERSION);
    if (!g_api)
    {
        error = "the installed ONNX Runtime is older than the plugin expects (needs API version "
            + std::to_string(ORT_API_VERSION) + ", found " + g_version + ").";
        return false;
    }

    try
    {
        (void)environment();
    }
    catch (const std::exception& e)
    {
        error = std::string("ONNX Runtime environment could not be created: ") + e.what();
        g_api = nullptr;
        return false;
    }
    return true;
#else
    (void)modules_directory;
    error = "ONNX Runtime loading is only implemented for Windows builds.";
    return false;
#endif
}

} // namespace ps4_stereo::onnx
