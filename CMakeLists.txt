# Native OpenTrack 2026.1.0 tracker module: PS4 Stereo NeuralNet (Experimental).
#
# Drop this folder into an OpenTrack 2026.1.0 source checkout as:
#   <opentrack-root>/tracker-ps4-stereo/
#
# ONNX Runtime is loaded dynamically from OpenTrack's modules/ directory at
# runtime, so this module requires neither OpenCV nor an ONNX Runtime import
# library.
set(ps4-stereo-root "${CMAKE_CURRENT_LIST_DIR}")

otr_module(tracker-ps4-stereo SOURCES
    "${ps4-stereo-root}/src/calibration/calibration_profile.cpp"
    "${ps4-stereo-root}/src/camera/camera_capture.cpp"
    "${ps4-stereo-root}/src/image/gray_image.cpp"
    "${ps4-stereo-root}/src/neuralnet/head_models.cpp"
    "${ps4-stereo-root}/src/neuralnet/onnx_runtime.cpp"
    "${ps4-stereo-root}/src/pose/afk_hold.cpp"
    "${ps4-stereo-root}/src/pose/pose_math.cpp"
    "${ps4-stereo-root}/src/stereo/stereo_frame_splitter.cpp"
    "${ps4-stereo-root}/src/tracker/eye_tracking.cpp"
    "${ps4-stereo-root}/src/tracker/ps4_stereo_dialog.cpp"
    "${ps4-stereo-root}/src/tracker/ps4_stereo_tracker.cpp"
    "${ps4-stereo-root}/src/tracker/ps4_stereo_wizard.cpp"
    )

target_include_directories(${self} PRIVATE
    "${ps4-stereo-root}/src"
    "${ps4-stereo-root}/vendor/onnxruntime/include"
    )

target_link_libraries(${self} PRIVATE opentrack-video)
if(WIN32)
    target_link_libraries(${self} PRIVATE advapi32)
endif()

if(MSVC)
    target_compile_options(${self} PRIVATE /utf-8)
endif()
