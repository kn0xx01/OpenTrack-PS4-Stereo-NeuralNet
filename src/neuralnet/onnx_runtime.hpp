#pragma once

#include <onnxruntime_c_api.h>

#include <string>

// Thin owner of the ONNX Runtime installation that ships with OpenTrack.
//
// OpenTrack's modules directory already contains onnxruntime.dll together with
// the head tracking models, so the plugin loads that DLL at runtime instead of
// linking an import library. This keeps the module free of extra build
// dependencies while using the exact runtime the application ships.
namespace ps4_stereo::onnx
{

// Loads onnxruntime.dll and creates the runtime environment. `modules_directory`
// is the directory of the running OpenTrack modules; the DLL is also looked up
// on the default search path. Idempotent.
bool load(const std::string& modules_directory, std::string& error);

bool available();
const OrtApi* api();
std::string version_string();

// Creates the shared environment on first use. Returns nullptr when the runtime
// is not available.
OrtEnv* environment();

// Releases a status object, throwing std::runtime_error with the runtime's
// message when the status describes a failure.
void throw_on_error(OrtStatus* status, const char* what);

} // namespace ps4_stereo::onnx
