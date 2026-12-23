# Reproducible Windows x64 CUDA build with explicit GPU architectures.
# Usage: scripts\build-windows-cuda.ps1 -BuildDir <dir> [-Source <dir>] [-CudaArch "75-real;89-real"] [-CudaPath <toolkit dir>]
# With several CUDA toolkits installed, pass -CudaPath: otherwise CMake takes the one it finds first.
param(
    [Parameter(Mandatory = $true)][string]$BuildDir,
    [string]$Source = "",
    [string]$CudaArch = "75-real;89-real",
    # CUDA toolkit to build with, e.g. "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
    [string]$CudaPath = "",
    # extra header directory, e.g. for nvml.h when the toolkit was installed without the NVML headers
    [string]$ExtraInclude = "",
    [int]$Jobs = [Math]::Max(1, [int]$env:NUMBER_OF_PROCESSORS - 1)
)
$ErrorActionPreference = "Stop"
if (-not $Source) { $Source = Split-Path -Parent $PSScriptRoot }

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -version "[17.0,18.0)" -latest -products * -property installationPath
if (-not $vs) { throw "Visual Studio 2022 with C++ tools not found" }
$vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvarsall.bat"
$ninja = Join-Path $vs "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"

if ($CudaPath) {
    $CudaPath = (Resolve-Path -LiteralPath $CudaPath).Path
    if (-not (Test-Path -LiteralPath "$CudaPath\bin\nvcc.exe")) { throw "no nvcc.exe in $CudaPath\bin" }
    $cudaCmake = $CudaPath.Replace('\', '/')
}

$configure = @(
    "cmake", "-S", "`"$Source`"", "-B", "`"$BuildDir`"", "-G", "`"Ninja Multi-Config`"",
    "-DGGML_BACKEND_DL=ON", "-DGGML_NATIVE=OFF", "-DGGML_CPU_ALL_VARIANTS=ON",
    "-DGGML_CUDA=ON", "`"-DCMAKE_CUDA_ARCHITECTURES=$CudaArch`"",
    $(if ($CudaPath) { "`"-DCMAKE_CUDA_COMPILER=$cudaCmake/bin/nvcc.exe`""; "`"-DCUDAToolkit_ROOT=$cudaCmake`"" }),
    "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF",
    "-DLLAMA_BUILD_EXAMPLES=OFF"
) | ForEach-Object { $_ }
$configure = $configure -join " "
$build = "cmake --build `"$BuildDir`" --config Release -j $Jobs"

$batch = Join-Path ([IO.Path]::GetTempPath()) "llama-cuda-build-$PID.cmd"
@(
    "@echo off",
    "call `"$vcvars`" x64 >nul || exit /b 1",
    "set `"PATH=$ninja;%PATH%`"",
    $(if ($CudaPath) { "set `"CUDA_PATH=$CudaPath`""; "set `"PATH=$CudaPath\bin;$CudaPath\bin\x64;%PATH%`"" }),
    $(if ($ExtraInclude) { "set `"INCLUDE=%INCLUDE%;$ExtraInclude`"" }),
    "$($configure.Replace('%', '%%')) || exit /b 1",
    "$build || exit /b 1"
) | ForEach-Object { $_ } | Set-Content -LiteralPath $batch -Encoding Ascii
try {
    cmd /d /c $batch
    if ($LASTEXITCODE -ne 0) { throw "build failed with exit code $LASTEXITCODE" }
} finally {
    Remove-Item -LiteralPath $batch -ErrorAction SilentlyContinue
}
