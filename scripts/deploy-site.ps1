# Publishes site/ (studio.aertak.com), with any films in site/assets/video, over SSH.
#   .\scripts\deploy-site.ps1 -Target user@host -Port 22
# Feedback kept on the server (site/data/feedback, site/reports) is left as it is.
param(
    [Parameter(Mandatory = $true)][string]$Target,
    [int]$Port = 22,
    [string]$Folder = "domains/aertak.com/public_html/studio"
)
$ErrorActionPreference = "Stop"
$site = Join-Path $PSScriptRoot "..\site"
$pack = Join-Path $env:TEMP "aertak-site.tgz"
tar -C $site -czf $pack --exclude=./data/feedback --exclude=./reports/2* .
if ($LASTEXITCODE) { throw "tar failed" }
scp -q -P $Port $pack "${Target}:aertak-site.tgz"
if ($LASTEXITCODE) { throw "upload failed" }
ssh -p $Port $Target "mkdir -p ~/$Folder && tar -xzf ~/aertak-site.tgz -C ~/$Folder && rm ~/aertak-site.tgz"
if ($LASTEXITCODE) { throw "unpacking on the server failed" }
Remove-Item $pack
Write-Host "Published to $Folder"
