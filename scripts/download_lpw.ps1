[CmdletBinding()]
param(
    [string]$OutputDir,
    [string]$LocalZip,
    [switch]$Download,
    [switch]$ExtractLocalZip,
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $OutputDir) {
    $OutputDir = Join-Path $RepoRoot "data\raw"
}
if (-not $LocalZip) {
    $LocalZip = Join-Path $RepoRoot "LPW.zip"
}

$DatasetApi = "https://darus.uni-stuttgart.de/api/datasets/:persistentId/?persistentId=doi:10.18419/DARUS-3237"

function Ensure-Directory {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) {
        New-Item -ItemType Directory -Force -Path $Path | Out-Null
    }
}

function Get-TargetPath {
    param($FileEntry)
    $relativePath = Join-Path $FileEntry.directoryLabel $FileEntry.label
    $relativePath = $relativePath -replace "/", [System.IO.Path]::DirectorySeparatorChar
    return Join-Path $OutputDir $relativePath
}

if (-not $Download -and -not $ExtractLocalZip) {
    Write-Host "LPW helper"
    Write-Host ""
    Write-Host "Use one of these commands:"
    Write-Host "  powershell -ExecutionPolicy Bypass -File scripts\download_lpw.ps1 -ExtractLocalZip"
    Write-Host "  powershell -ExecutionPolicy Bypass -File scripts\download_lpw.ps1 -Download"
    Write-Host ""
    Write-Host "Raw files will be written under: $OutputDir"
    exit 0
}

Ensure-Directory -Path $OutputDir

if ($ExtractLocalZip) {
    if (-not (Test-Path -LiteralPath $LocalZip)) {
        throw "Local LPW archive not found: $LocalZip"
    }

    Write-Host "Extracting local archive: $LocalZip"
    Write-Host "Destination: $OutputDir"
    tar -xf $LocalZip -C $OutputDir
    Write-Host "Done."
}

if ($Download) {
    Write-Host "Fetching LPW metadata from DaRUS..."
    $metadata = Invoke-RestMethod -Uri $DatasetApi
    $files = $metadata.data.latestVersion.files
    $totalBytes = ($files | ForEach-Object { $_.dataFile.filesize } | Measure-Object -Sum).Sum

    Write-Host ("Files: {0}" -f $files.Count)
    Write-Host ("Total size: {0:N2} GB" -f ($totalBytes / 1GB))
    Write-Host "Destination: $OutputDir"

    $index = 0
    foreach ($file in $files) {
        $index += 1
        $target = Get-TargetPath -FileEntry $file
        $targetDir = Split-Path -Parent $target
        Ensure-Directory -Path $targetDir

        $expectedSize = [int64]$file.dataFile.filesize
        if ((Test-Path -LiteralPath $target) -and -not $Force) {
            $actualSize = (Get-Item -LiteralPath $target).Length
            if ($actualSize -eq $expectedSize) {
                Write-Host ("[{0}/{1}] Skipping existing {2}" -f $index, $files.Count, $target)
                continue
            }
        }

        $url = "https://darus.uni-stuttgart.de/api/access/datafile/$($file.dataFile.id)"
        Write-Host ("[{0}/{1}] Downloading {2}" -f $index, $files.Count, $target)
        Invoke-WebRequest -Uri $url -OutFile $target

        if ($file.dataFile.md5) {
            $actualMd5 = (Get-FileHash -Algorithm MD5 -LiteralPath $target).Hash.ToLowerInvariant()
            $expectedMd5 = $file.dataFile.md5.ToLowerInvariant()
            if ($actualMd5 -ne $expectedMd5) {
                throw "Checksum mismatch for $target. Expected $expectedMd5, got $actualMd5."
            }
        }
    }

    Write-Host "Done."
}
