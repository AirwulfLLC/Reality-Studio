# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.
#
# Installs Aertak Reality Studio into this folder with a Python of its own (runtime\python), so the
# install needs nothing outside it. D3D12's Agility SDK, which ships with SlangPy, only loads when
# python.exe is on the same drive as the SDK: a venv runs the base Python, often on another drive.
#
#   powershell -ExecutionPolicy Bypass -File install.ps1 [-Dev] [-Constraints installer\requirements.lock]

param([switch]$Dev, [string]$Constraints)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$runtime = Join-Path $root "runtime\python"
$python = Join-Path $runtime "python.exe"
$version = "3.11.9"

function Find-Python {
    # An installed CPython 3.11, to copy: it needs no download.
    foreach ($candidate in @(@("python"), @("py", "-3.11"))) {
        try {
            $exe = $candidate[0]; $rest = if ($candidate.Count -gt 1) { $candidate[1..($candidate.Count - 1)] } else { @() }
            $prefix = & $exe @rest -c "import sys; print(sys.base_prefix if sys.version_info[:2] == (3, 11) else '')" 2>$null
            if ($LASTEXITCODE -eq 0 -and $prefix -and (Test-Path (Join-Path $prefix "python.exe"))) { return $prefix.Trim() }
        } catch {}
    }
    return $null
}

if (-not (Test-Path $python)) {
    New-Item -ItemType Directory -Force (Split-Path $runtime) | Out-Null
    $prefix = Find-Python
    if ($prefix) {
        Write-Host "Copying Python from $prefix"
        Copy-Item -Recurse -Path $prefix -Destination $runtime
        $site = Join-Path $runtime "Lib\site-packages"
        Get-ChildItem $site | Where-Object { $_.Name -notmatch "^(pip|setuptools)" -and $_.Name -ne "README.txt" } |
            Remove-Item -Recurse -Force
    } else {
        # Python.org's own package of a full CPython (nuget.org/packages/python).
        $zip = Join-Path $env:TEMP "aertak-python-$version.zip"
        Write-Host "Downloading Python $version from nuget.org"
        Invoke-WebRequest "https://www.nuget.org/api/v2/package/python/$version" -OutFile $zip
        $unpacked = Join-Path $env:TEMP "aertak-python-$version"
        Expand-Archive -Force $zip $unpacked
        Move-Item (Join-Path $unpacked "tools") $runtime
        Remove-Item -Recurse -Force $unpacked, $zip
        & $python -m ensurepip --upgrade
    }
}

& $python -m pip install --upgrade --no-warn-script-location pip
$target = if ($Dev) { "$root[dev]" } else { $root }
$pinned = if ($Constraints) { @("-c", $Constraints) } else { @() }
& $python -m pip install --no-warn-script-location @pinned -e $target
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
& $python -c "import slangpy; print('Aertak is installed:', slangpy.__version__)"
