param(
    [string]$Target = "",
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
$CargoTomlPath = Join-Path $RepoRoot "Cargo.toml"
$CargoToml = Get-Content -Raw $CargoTomlPath
if ($CargoToml -notmatch '(?ms)^\[workspace\.package\].*?^version\s*=\s*"([^"]+)"') {
    throw "Could not determine [workspace.package] version from $CargoTomlPath"
}
$Version = $Matches[1]

if (-not $SkipBuild) {
    $cargoArgs = @("build", "--release", "-p", "uzu-windows")
    if (-not [string]::IsNullOrWhiteSpace($Target)) {
        $cargoArgs += @("--target", $Target)
    }
    & cargo @cargoArgs
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build --release -p uzu-windows failed with exit code $LASTEXITCODE"
    }
}

$ReleaseDir = if ([string]::IsNullOrWhiteSpace($Target)) {
    Join-Path $RepoRoot "target\release"
} else {
    Join-Path $RepoRoot "target\$Target\release"
}

$BinPath = Join-Path $ReleaseDir "uzu-windows.exe"
if (-not (Test-Path $BinPath)) {
    throw "Release binary not found at $BinPath"
}

$IconPath = Join-Path $PSScriptRoot "icon.ico"
if (-not (Test-Path $IconPath)) {
    throw "Icon file not found at $IconPath"
}

$OutDir = Join-Path $ReleaseDir "bundle\nsis"
New-Item -ItemType Directory -Force $OutDir | Out-Null
$OutFile = Join-Path $OutDir "Uzu_${Version}_x64-setup.exe"

$makensis = $null
$cmd = Get-Command makensis.exe -ErrorAction SilentlyContinue
if ($cmd) {
    $makensis = $cmd.Source
}
if (-not $makensis) {
    $candidates = @(
        "C:\Program Files (x86)\NSIS\makensis.exe",
        "C:\Program Files\NSIS\makensis.exe",
        (Join-Path $env:LOCALAPPDATA "tauri\NSIS\makensis.exe")
    )
    foreach ($candidate in $candidates) {
        if (Test-Path $candidate) {
            $makensis = $candidate
            break
        }
    }
}
if (-not $makensis) {
    throw "makensis.exe not found on PATH or standard NSIS locations"
}

$NsiScript = Join-Path $PSScriptRoot "uzu.nsi"
& $makensis "/DVERSION=$Version" "/DBIN_PATH=$BinPath" "/DICON_PATH=$IconPath" "/DOUT_FILE=$OutFile" $NsiScript
if ($LASTEXITCODE -ne 0) {
    throw "makensis failed with exit code $LASTEXITCODE"
}

Write-Output "Built Windows installer: $OutFile"
