@echo off
rem Installs opentrack-tracker-ps4-stereo.dll into OpenTrack's modules\ folder.
rem Close OpenTrack first and run this script as Administrator.
rem Optional: pass a custom OpenTrack modules directory as argument 1.
setlocal
set "ROOT=%~dp0"
set "DEST=%~1"
if "%DEST%"=="" set "DEST=C:\Program Files (x86)\opentrack\modules"

if not exist "%DEST%" (
    echo Could not find OpenTrack modules directory:
    echo   "%DEST%"
    echo Pass your custom modules folder as an argument, e.g.:
    echo   install.cmd "D:\Apps\opentrack\modules"
    exit /b 1
)
if not exist "%ROOT%bin\opentrack-tracker-ps4-stereo.dll" (
    echo Missing "%ROOT%bin\opentrack-tracker-ps4-stereo.dll".
    exit /b 1
)

copy /y "%ROOT%bin\opentrack-tracker-ps4-stereo.dll" "%DEST%\" > nul
if errorlevel 1 (
    echo Failed to copy DLL. Close OpenTrack and run this script as Administrator.
    exit /b 1
)

echo Installed successfully:
echo   "%DEST%\opentrack-tracker-ps4-stereo.dll"
echo.
echo Launch OpenTrack and select "PS4 Stereo NeuralNet" as your Tracker.
