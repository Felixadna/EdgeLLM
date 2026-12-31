param(
    [string]$Prompt = "What is a GPU?",
    [ValidateSet("0.6B","4B")][string]$Size = "4B",
    [ValidateSet(0,64,128)][int]$Group = 128,
    [ValidateRange(1,2048)][int]$Tokens = 64,
    [string]$CudaDllDir = "",
    [string]$TextDllDir = ""
)
$ErrorActionPreference = "Stop"
$base = Split-Path -Parent (Get-Command python -CommandType Application | Select-Object -First 1).Source
if (-not $TextDllDir) { $TextDllDir = Join-Path $base "Library/bin" }
if (-not $CudaDllDir) {
    $candidates = @((Join-Path $base "Lib/site-packages/torch/lib"))
    $candidates += @(Get-ChildItem -Path (Join-Path $base "envs/*/Lib/site-packages/torch/lib") -Directory -ErrorAction SilentlyContinue | ForEach-Object FullName)
    foreach ($folder in $candidates) {
        if ((Test-Path (Join-Path $folder "nvrtc64_120_0.dll")) -and (Test-Path (Join-Path $folder "cublas64_12.dll"))) {
            $CudaDllDir = $folder
            break
        }
    }
}
$previous = $env:PATH
$oldEncoding = [Console]::OutputEncoding
$OutputEncoding = [Text.UTF8Encoding]::new($false)
Push-Location (Join-Path $PSScriptRoot "..")
try {
    [Console]::OutputEncoding = $OutputEncoding
    $env:PATH = "$CudaDllDir;$TextDllDir;$previous"
    $file = "models/$Size/$Group.edge"
    if (-not (Test-Path $file)) { throw "Missing converted model $file" }
    $Prompt | & ./build-win/edgellm-cli.exe --model $file --prompt - --chat --new $Tokens --chunk 64 --w4 hybrid --splits 8 --graph
    if ($LASTEXITCODE -ne 0) { throw "CLI failed with code $LASTEXITCODE" }
} finally {
    Pop-Location
    [Console]::OutputEncoding = $oldEncoding
    $env:PATH = $previous
}