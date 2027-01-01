param(
    [string]$Zig = "zig",
    [string]$CudaDllDir = "",
    [string]$TextDllDir = "",
    [switch]$Full,
    [switch]$Gpu
)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if ($CudaDllDir) { $env:PATH = "$CudaDllDir;$env:PATH" }
if ($TextDllDir) { $env:PATH = "$TextDllDir;$env:PATH" }
New-Item -ItemType Directory -Force build-win | Out-Null
$targets = @{
    "test-core"="tests/core.cpp"
    "test-pages"="tests/pages.cpp"
    "edgellm-cli"="apps/cli.cpp"
}
if ($Gpu) {
    $targets["test-gpu"]="tests/smoke.cpp"
    $targets["test-operators"]="tests/operators.cpp"
}
if ($Full) {
    foreach ($app in @("throughput","score","linear","bench","gemm","worker")) {
        $targets["edgellm-$app"]="apps/$app.cpp"
    }
    $targets["test-batch"]="tests/batch.cpp"
}
foreach ($name in $targets.Keys) {
    $file = "build-win/$name.exe"
    & $Zig c++ -std=c++17 -O2 -Iinclude $targets[$name] -o $file
    if ($LASTEXITCODE -ne 0) { throw "Build failed for $name" }
    if ($name.StartsWith("test-") -and $name -ne "test-batch") {
        & $file
        if ($LASTEXITCODE -ne 0) { throw "Test failed for $name" }
    }
}