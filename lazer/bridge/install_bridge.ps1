# Builds the osu-rl research build of osu!lazer: a clone of ppy/osu at the commit the patch was made on, the patch
# applied on a branch of its own, then a Release build. Test mode (python -m testmode) plays in this build.
#
#   powershell -ExecutionPolicy Bypass -File lazer\bridge\install_bridge.ps1 [-OsuRepo ..\ppy-osu] [-NoBuild]
#
# Needs git and the .NET 10 SDK. The default clone is ppy-osu next to this repository, where testmode looks for the
# game (or set OSU_RL_FORK_EXE to the osu!.exe it builds).
param(
    [string]$OsuRepo = (Join-Path $PSScriptRoot "..\..\..\ppy-osu"),
    [string]$Branch = "osu-rl-bridge",
    [switch]$NoBuild
)
$ErrorActionPreference = "Stop"
$Base = "845336e3c1235f16b24bc4380fa7a6dc0cf7cd91"  # ppy/osu master, 2026-10-30 ("Update framework (#39104)")
$Patch = Join-Path $PSScriptRoot "osu-rl-bridge.patch"

function Invoke-Git { git -C $OsuRepo @args; if ($LASTEXITCODE) { throw "git $args failed" } }

if (-not (Test-Path (Join-Path $OsuRepo ".git"))) {
    Write-Host "cloning ppy/osu into $OsuRepo"
    git clone https://github.com/ppy/osu $OsuRepo
    if ($LASTEXITCODE) { throw "git clone failed" }
}
$OsuRepo = (Resolve-Path $OsuRepo).Path

git -C $OsuRepo cat-file -e "$Base^{commit}" 2>$null
if ($LASTEXITCODE) { Invoke-Git fetch origin }

if (git -C $OsuRepo status --porcelain) { throw "$OsuRepo has uncommitted changes: commit or stash them first" }

git -C $OsuRepo rev-parse --verify --quiet "refs/heads/$Branch" > $null
if (-not $LASTEXITCODE) {
    Write-Host "branch $Branch already exists in ${OsuRepo}: checking it out as it is (delete it to apply the patch afresh)"
    Invoke-Git checkout $Branch
} else {
    Invoke-Git checkout -b $Branch $Base
    Invoke-Git apply --whitespace=nowarn $Patch
    Invoke-Git add -A
    Invoke-Git -c user.name=osu-rl -c user.email=osu-rl@localhost commit -q -m "osu-rl bridge (research build, not for upstream)"
    Write-Host "patch applied on branch $Branch"
}

if ($NoBuild) { return }
Push-Location $OsuRepo
try {
    dotnet build osu.Desktop -c Release
    if ($LASTEXITCODE) { throw "dotnet build failed" }
} finally { Pop-Location }
$Exe = Join-Path $OsuRepo "osu.Desktop\bin\Release\net10.0\osu!.exe"
Write-Host ""
Write-Host "built: $Exe"
Write-Host "test mode finds it there when ppy-osu is next to this repository; otherwise set OSU_RL_FORK_EXE to it."
