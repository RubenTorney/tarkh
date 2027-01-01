param(
    [string]$Arch = "x86-64-v3",
    [string]$Out = "dist\windows\quanta_core-windows-x86_64.exe",
    [string]$Compiler = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

function Resolve-CxxCompiler {
    param([string]$Requested)
    if ($Requested -and (Test-Path $Requested)) { return $Requested }
    if ($Requested) {
        $cmd = Get-Command $Requested -ErrorAction SilentlyContinue
        if ($cmd) { return $cmd.Source }
    }
    $candidates = @()
    if ($env:MSYS2_ROOT) {
        $candidates += (Join-Path $env:MSYS2_ROOT "clang64\bin\clang++.exe")
        $candidates += (Join-Path $env:MSYS2_ROOT "ucrt64\bin\g++.exe")
    }
    $candidates += @(
        "C:\msys64\clang64\bin\clang++.exe",
        "C:\msys64\ucrt64\bin\g++.exe",
        "C:\msys64\mingw64\bin\g++.exe"
    )
    $candidates = $candidates | Where-Object { $_ -and (Test-Path $_) }
    foreach ($c in $candidates) {
        return $c
    }
    foreach ($name in @("clang++", "g++")) {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if ($cmd) { return $cmd.Source }
    }
    throw "No MinGW-w64 clang++ or g++ compiler found. Install MSYS2 (mingw-w64-clang-x86_64-clang or mingw-w64-ucrt-x86_64-gcc) or pass -Compiler."
}

$Cxx = Resolve-CxxCompiler -Requested $Compiler
$CxxBin = Split-Path -Parent $Cxx
if ($CxxBin -and (Test-Path $CxxBin)) {
    $env:PATH = "$CxxBin;$env:PATH"
}
Write-Host "Using C++ compiler: $Cxx"
& $Cxx --version | Select-Object -First 2

$OutDir = Split-Path -Parent $Out
if ($OutDir -and -not (Test-Path $OutDir)) {
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
}

$Flags = @(
    "-std=c++20",
    "-O3",
    "-march=$Arch",
    "-pthread",
    "-fno-math-errno",
    "-fno-trapping-math",
    "-D_FILE_OFFSET_BITS=64",
    "-Iquanta_core",
    "quanta_core/main.cpp",
    "-lws2_32",
    "-lpsapi",
    "-Wl,--stack,8388608",
    "-static",
    "-o", $Out
)

Write-Host "Building $Out (arch=$Arch)..."
& $Cxx @Flags
if ($LASTEXITCODE -ne 0) {
    throw "quanta_core Windows build failed with exit code $LASTEXITCODE"
}

Write-Host "Running smoke test (--help)..."
& $Out --help | Select-Object -First 12
if ($LASTEXITCODE -ne 0) {
    throw "quanta_core smoke test failed with exit code $LASTEXITCODE"
}

$Hash = (Get-FileHash $Out -Algorithm SHA256).Hash.ToLower()
$Leaf = Split-Path -Leaf $Out
"$Hash  $Leaf" | Out-File -Encoding ascii "$Out.sha256"
Get-Item $Out, "$Out.sha256" | Format-Table Name, Length, LastWriteTime
