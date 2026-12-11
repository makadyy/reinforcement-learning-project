[CmdletBinding()]
param(
    [string]$ProjectRoot = (Get-Location).Path,
    [Parameter(Mandatory = $true)]
    [string]$BackupPath
)
$ErrorActionPreference = 'Stop'

function Find-ProjectRoot([string]$Start) {
    $p = (Resolve-Path -LiteralPath $Start).Path
    while ($p) {
        if ((Test-Path (Join-Path $p 'backend/app/main.py')) -and
            (Test-Path (Join-Path $p 'frontend/package.json'))) { return $p }
        $parent = Split-Path $p -Parent
        if (-not $parent -or $parent -eq $p) { break }
        $p = $parent
    }
    throw "Could not find the OMNISTOCK project root from '$Start'."
}

$ProjectRoot = Find-ProjectRoot $ProjectRoot
$BackupPath = (Resolve-Path -LiteralPath $BackupPath).Path
$StatePath = Join-Path $BackupPath 'install_state.json'
if (-not (Test-Path $StatePath -PathType Leaf)) { throw "Install state was not found: $StatePath" }
$State = Get-Content -LiteralPath $StatePath -Raw | ConvertFrom-Json
if ((Resolve-Path -LiteralPath $State.ProjectRoot).Path -ne $ProjectRoot) {
    throw "Backup belongs to '$($State.ProjectRoot)', not '$ProjectRoot'."
}

$Snapshot = Join-Path $BackupPath 'source_snapshot'
if (Test-Path $Snapshot) {
    Get-ChildItem -LiteralPath $Snapshot -File -Recurse | ForEach-Object {
        $rel = $_.FullName.Substring($Snapshot.Length).TrimStart([char[]]@('\','/'))
        $dest = Join-Path $ProjectRoot $rel
        New-Item -ItemType Directory -Force -Path (Split-Path $dest -Parent) | Out-Null
        Copy-Item -LiteralPath $_.FullName -Destination $dest -Force
    }
}

foreach ($rel in @($State.CreatedFiles)) {
    if ([string]::IsNullOrWhiteSpace([string]$rel)) { continue }
    $target = Join-Path $ProjectRoot ([string]$rel)
    if (Test-Path -LiteralPath $target) {
        Remove-Item -LiteralPath $target -Recurse -Force
    }
}

# Preserve any post-install checkpoints/results before restoring the previous set.
foreach ($folderName in @('legacy_12x12_checkpoints','legacy_12x12_results')) {
    $archive = Join-Path $BackupPath $folderName
    if (Test-Path $archive) {
        $relative = if ($folderName -eq 'legacy_12x12_checkpoints') { 'backend/data/checkpoints' } else { 'backend/results' }
        $destRoot = Join-Path $ProjectRoot $relative
        New-Item -ItemType Directory -Force -Path $destRoot | Out-Null
        $postRoot = Join-Path $BackupPath ("post_rollback_" + $folderName)
        foreach ($item in (Get-ChildItem -LiteralPath $archive -Force)) {
            $dest = Join-Path $destRoot $item.Name
            if (Test-Path -LiteralPath $dest) {
                New-Item -ItemType Directory -Force -Path $postRoot | Out-Null
                Move-Item -LiteralPath $dest -Destination (Join-Path $postRoot $item.Name) -Force
            }
            Move-Item -LiteralPath $item.FullName -Destination $destRoot -Force
        }
    }
}

$Legacy = Join-Path $BackupPath 'legacy_9x7_prototype'
if (Test-Path $Legacy) {
    foreach ($item in (Get-ChildItem -LiteralPath $Legacy -Force)) {
        $dest = Join-Path $ProjectRoot $item.Name
        if (Test-Path -LiteralPath $dest) {
            $conflictRoot = Join-Path $BackupPath 'post_rollback_root_conflicts'
            New-Item -ItemType Directory -Force -Path $conflictRoot | Out-Null
            Move-Item -LiteralPath $dest -Destination (Join-Path $conflictRoot $item.Name) -Force
        }
        Move-Item -LiteralPath $item.FullName -Destination $ProjectRoot -Force
    }
}

$VisualTarget = Join-Path $ProjectRoot 'OMNISTOCK_VISUAL_IMPLEMENTATION_PACK'
$previousVisual = Join-Path $BackupPath 'previous_visual_pack'
# Check the physical backup too: this also recovers if writing install_state.json
# failed immediately after the original visual directory was moved.
if ($State.VisualBackupDone -or (Test-Path -LiteralPath $previousVisual)) {
    if (Test-Path $VisualTarget) { Remove-Item -LiteralPath $VisualTarget -Recurse -Force }
    if (Test-Path $previousVisual) { Move-Item -LiteralPath $previousVisual -Destination $VisualTarget -Force }
} elseif (-not $State.VisualExistedBefore -and $State.VisualInstalled -and (Test-Path $VisualTarget)) {
    Remove-Item -LiteralPath $VisualTarget -Recurse -Force
}

$Dist = Join-Path $ProjectRoot 'frontend/dist'
if ($State.DistBackupReady) {
    if (Test-Path $Dist) { Remove-Item -LiteralPath $Dist -Recurse -Force }
    $distBackup = Join-Path $BackupPath 'previous_frontend_dist'
    if (Test-Path $distBackup) { Copy-Item -LiteralPath $distBackup -Destination $Dist -Recurse -Force }
} elseif (-not $State.DistExistedBefore -and $State.DistBuildAttempted -and (Test-Path $Dist)) {
    Remove-Item -LiteralPath $Dist -Recurse -Force
}

# Restore all archived files not covered by the dedicated artifact folders.
foreach ($move in @($State.MovedItems)) {
    if ($move.Archive -like 'legacy_12x12_checkpoints/*' -or
        $move.Archive -like 'legacy_12x12_results/*' -or
        $move.Archive -like 'legacy_9x7_prototype/*') { continue }
    $src = Join-Path $BackupPath ([string]$move.Archive)
    $dest = Join-Path $ProjectRoot ([string]$move.Source)
    if (Test-Path -LiteralPath $src) {
        New-Item -ItemType Directory -Force -Path (Split-Path $dest -Parent) | Out-Null
        if (Test-Path -LiteralPath $dest) { Remove-Item -LiteralPath $dest -Recurse -Force }
        Move-Item -LiteralPath $src -Destination $dest -Force
    }
}

Write-Host 'OMNISTOCK merged repair rolled back.' -ForegroundColor Green
Write-Host "Restored project snapshot from: $BackupPath" -ForegroundColor Cyan
