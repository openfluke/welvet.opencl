# Build welvet.opencl on Windows ARM64 with llvm-mingw Clang (same style as welvet.qnn).
param(
    [switch]$InstallGo
)

$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Deps = Join-Path $Root '.deps'
$Headers = Join-Path $Deps 'OpenCL-Headers'
$Build = Join-Path $Root 'build-windows-arm64'
$MingwBin = if ($env:LLVM_MINGW_BIN) { $env:LLVM_MINGW_BIN } else { 'C:\llvm-mingw\bin' }

function Require-Tool([string]$Name) {
    $path = Join-Path $MingwBin $Name
    if (-not (Test-Path $path)) { throw "Missing $path (set LLVM_MINGW_BIN)" }
    return $path
}

$Clang = Require-Tool 'aarch64-w64-mingw32-clang++.exe'
$DllTool = Require-Tool 'dlltool.exe'
$Gendef = Require-Tool 'gendef.exe'

if (-not (Test-Path (Join-Path $Headers 'CL\cl.h'))) {
    New-Item -ItemType Directory -Force -Path $Deps | Out-Null
    $Archive = Join-Path $Deps 'OpenCL-Headers.tgz'
    Invoke-WebRequest -Uri 'https://codeload.github.com/KhronosGroup/OpenCL-Headers/tar.gz/refs/tags/v2025.07.22' -OutFile $Archive
    tar -xzf $Archive -C $Deps
    $Extracted = Get-ChildItem $Deps -Directory | Where-Object { $_.Name -like 'OpenCL-Headers-*' } | Select-Object -First 1
    if ($Extracted) {
        if (Test-Path $Headers) { Remove-Item -Recurse -Force $Headers }
        Rename-Item $Extracted.FullName $Headers
    }
}

$OpenCLDef = Join-Path $Deps 'OpenCL.def'
$OpenCLImport = Join-Path $Deps 'libOpenCL.dll.a'
if (-not (Test-Path $OpenCLImport)) {
    $OpenCLSys = Join-Path $env:WINDIR 'System32\OpenCL.dll'
    if (-not (Test-Path $OpenCLSys)) { throw "System OpenCL not found: $OpenCLSys" }
    New-Item -ItemType Directory -Force -Path $Deps | Out-Null
    if (Test-Path $OpenCLDef) { Remove-Item -Force $OpenCLDef }
    Push-Location $Deps
    try {
        & $Gendef $OpenCLSys | Out-Null
        if (-not (Test-Path $OpenCLDef)) { throw "gendef did not write $OpenCLDef (cwd was $Deps)" }
        & $DllTool -d $OpenCLDef -l (Split-Path -Leaf $OpenCLImport) -D 'OpenCL.dll'
        if (-not (Test-Path $OpenCLImport)) { throw "dlltool did not write $OpenCLImport" }
    } finally {
        Pop-Location
    }
}

$env:PATH = "$MingwBin;$env:PATH"
$HeadersCmake = ($Headers -replace '\\', '/')
$OpenCLCmake = ($OpenCLImport -replace '\\', '/')

if (-not (Test-Path $Build) -or -not (Test-Path (Join-Path $Build 'build.ninja'))) {
    & cmake -S $Root -B $Build -G Ninja "-DCMAKE_BUILD_TYPE=Release" `
        "-DCMAKE_CXX_COMPILER=$Clang" `
        "-DOpenCL_INCLUDE_DIR=$HeadersCmake" `
        "-DOpenCL_LIBRARY=$OpenCLCmake" `
        -DWELVET_BUILD_SHARED=ON `
        -DWELVET_BUILD_TOOLS=OFF `
        -DWELVET_BUILD_EXAMPLES=ON `
        -DBUILD_TESTING=OFF
    if ($LASTEXITCODE -ne 0) { throw 'cmake configure failed' }
}

& cmake --build $Build --parallel
if ($LASTEXITCODE -ne 0) { throw 'cmake build failed' }

$Dll = Join-Path $Build 'libwelvet_opencl.dll'
if (-not (Test-Path $Dll)) {
    $Dll = Join-Path $Build 'welvet_opencl.dll'
}
if (-not (Test-Path $Dll)) { throw "built DLL not found under $Build" }
Write-Host "built: $Dll"

if ($InstallGo) {
    $GoRoot = if ($env:WELVET_GO_ROOT) { $env:WELVET_GO_ROOT } else { Join-Path $Root '..\welvet' }
    $GoRoot = (Resolve-Path $GoRoot).Path
    if (-not (Test-Path (Join-Path $GoRoot 'go.mod'))) { throw "Go welvet checkout not found: $GoRoot" }

    $Dest = Join-Path $GoRoot 'native\opencl\windows_arm64'
    $Include = Join-Path $GoRoot 'native\opencl\include'
    New-Item -ItemType Directory -Force -Path $Dest, $Include | Out-Null

    $InstalledDll = Join-Path $Dest 'libwelvet_opencl.dll'
    Copy-Item -Force $Dll $InstalledDll
    $RuntimeBin = Join-Path (Split-Path $MingwBin -Parent) 'aarch64-w64-mingw32\bin'
    foreach ($rt in @('libc++.dll', 'libunwind.dll')) {
        $src = Join-Path $RuntimeBin $rt
        if (Test-Path $src) { Copy-Item -Force $src (Join-Path $Dest $rt) }
    }
    Copy-Item -Force (Join-Path $Root 'include\welvet_c.h') (Join-Path $Include 'welvet_opencl.h')
    $hash = (Get-FileHash -Algorithm SHA256 $InstalledDll).Hash.ToLower()
    Set-Content -Encoding ascii (Join-Path $Dest 'SHA256SUMS') "$hash  libwelvet_opencl.dll"

    $Version = (Select-String -Path (Join-Path $Root 'CMakeLists.txt') -Pattern 'project\(welvet_opencl VERSION (\S+)' |
        ForEach-Object { $_.Matches[0].Groups[1].Value })
    $headerHash = (Get-FileHash -Algorithm SHA256 (Join-Path $Include 'welvet_opencl.h')).Hash.ToLower()
    $Manifest = Join-Path $GoRoot 'native\opencl\MANIFEST.txt'
    $existing = if (Test-Path $Manifest) { Get-Content $Manifest } else { @() }
    $platforms = @()
    foreach ($line in $existing) {
        if ($line -like 'platforms=*') {
            $platforms = ($line.Substring('platforms='.Length) -split ',') | Where-Object { $_ }
        }
    }
    if ($platforms -notcontains 'windows_arm64') { $platforms += 'windows_arm64' }
    $body = @(
        'engine=welvet.opencl'
        "version=$Version"
        'model_abi=1'
        "platforms=$([string]::Join(',', $platforms))"
        'android_min_sdk=28'
        "$headerHash  include/welvet_opencl.h"
    )
    foreach ($platform in $platforms) {
        $libName = if ($platform -eq 'windows_arm64') { 'libwelvet_opencl.dll' } else { 'libwelvet_opencl.so' }
        $sumPath = Join-Path $GoRoot "native\opencl\$platform\SHA256SUMS"
        if (Test-Path $sumPath) {
            $sumLine = Get-Content $sumPath | Select-Object -First 1
            if ($sumLine -match '^([0-9a-f]+)') { $body += "$($Matches[1])  $platform/$libName" }
        }
    }
    Set-Content -Encoding ascii $Manifest $body
    Write-Host "installed: $InstalledDll"
}