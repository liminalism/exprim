<#
.SYNOPSIS
    Publishes the exprim 0.5.0 release stack (and its prerequisite codecs) to crates.io in dependency order.

.DESCRIPTION
    Topological publication sequence for exprim 0.5.0:
      Tier 1 (standalone codecs):
        1. jp2lam          0.5.0   (codecs/jp2lam/Cargo.toml)
        2. jbig2enc-rust   0.6.4   (codecs/jbig2enc-rust/Cargo.toml)
        3. jbig2enc-ffi    0.1.0   (codecs/jbig2enc-rust/ffi/Cargo.toml; skipped when -SkipJbig2Ffi is set)
      Tier 2 (leaf engine & colorimetry crates):
        4. exprim-color    0.5.0   (crates/exprim-color/Cargo.toml)
        5. exprim-core     0.5.0   (crates/exprim-core/Cargo.toml; depends on jp2lam 0.5.0 & jbig2enc-rust 0.6.4)
      Tier 3 (ink & prepress crates):
        6. exprim-ink      0.5.0   (crates/exprim-ink/Cargo.toml; depends on exprim-color 0.5.0)
        7. exprim-prepress 0.5.0   (crates/exprim-prepress/Cargo.toml; depends on exprim-core 0.5.0, exprim-color 0.5.0, jp2lam 0.5.0)
      Tier 4 (public facade):
        8. exprim          0.5.0   (Cargo.toml; depends on exprim-{core,color,ink,prepress} 0.5.0)
      Tier 5 (optional C11 ABI crate):
        9. exprim-ffi      0.5.0   (crates/exprim-ffi/Cargo.toml; skipped when -SkipExprimFfi is set)

    Safety & idempotency features:
      - Verifies clean git tree (unless -AllowDirty is combined with -DryRun or -ListOnly), manifest versions,
        zero foreign CMM dependencies (moxcms / lcms2-sys), flat control flow, AKR ledger validity, and
        `cargo package --list` file allowlists before publishing anything.
      - Queries the crates.io sparse index (`https://index.crates.io/`) before each crate so already-published
        versions are skipped idempotently if a run is resumed, and polls sparse-index visibility after each
        publish before moving to downstream dependents.

.PARAMETER DryRun
    Run preflight checks, `cargo package --list` audits, and local packaging checks without uploading anything to crates.io.

.PARAMETER ListOnly
    Print the ordered release plan and `cargo package --list` contents without compiling or publishing.

.PARAMETER AllowDirty
    Allow uncommitted working-tree changes during `-DryRun` or `-ListOnly` inspection (refused for live publishing).

.PARAMETER SkipPreflight
    Skip `akr check`, `tools/check-control-flow.py`, and zero-foreign-CMM tree checks (not recommended for live releases).

.PARAMETER SkipExprimFfi
    Omit `exprim-ffi` (Tier 5 optional C ABI crate).

.PARAMETER SkipJbig2Ffi
    Omit `jbig2enc-ffi` (optional C ABI companion crate for `jbig2enc-rust`).

.PARAMETER StartFrom
    Resume the ordered pipeline starting at the named crate (e.g. `exprim-core` or `exprim`).

.PARAMETER IndexTimeoutSeconds
    Maximum seconds to wait for crates.io sparse-index propagation after each live `cargo publish` (default: 180).
#>
[CmdletBinding()]
param(
    [switch]$DryRun,
    [switch]$ListOnly,
    [switch]$AllowDirty,
    [switch]$SkipPreflight,
    [switch]$SkipExprimFfi,
    [switch]$SkipJbig2Ffi,
    [string]$StartFrom = '',
    [int]$IndexTimeoutSeconds = 180
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $root

if ($AllowDirty -and -not ($DryRun -or $ListOnly)) {
    throw "-AllowDirty is only permitted with -DryRun or -ListOnly. Live crates.io publication requires a clean committed working tree."
}

function Invoke-Checked {
    param(
        [Parameter(Mandatory)][string]$Label,
        [Parameter(Mandatory)][scriptblock]$Action
    )
    Write-Host "==> $Label" -ForegroundColor Cyan
    & $Action
    if ($LASTEXITCODE -ne 0) {
        throw "$Label failed with exit code $LASTEXITCODE"
    }
}

function Assert-CleanGitTree {
    $status = & git status --porcelain
    if ($LASTEXITCODE -ne 0) {
        throw "git status failed with exit code $LASTEXITCODE"
    }
    if (-not [string]::IsNullOrWhiteSpace(($status -join "`n"))) {
        throw "Working tree has uncommitted changes. Commit or stash everything first (or pass -DryRun -AllowDirty to inspect packaging)."
    }
}

function Get-ManifestVersion {
    param([Parameter(Mandatory)][string]$ManifestPath)
    $lines = Get-Content -LiteralPath $ManifestPath
    $inPackage = $false
    foreach ($line in $lines) {
        if ($line -match '^\s*\[package\]\s*$') {
            $inPackage = $true
            continue
        }
        if ($inPackage -and $line -match '^\s*\[') {
            break
        }
        if ($inPackage -and $line -match '^\s*version\s*=\s*"([^"]+)"') {
            return $Matches[1]
        }
    }
    throw "Could not read [package] version from $ManifestPath"
}

function Assert-ZeroForeignCmm {
    param(
        [Parameter(Mandatory)][string]$Label,
        [Parameter(Mandatory)][string[]]$CargoTreeArgs
    )
    Write-Host "==> Dependency audit ($Label): zero moxcms & zero lcms2-sys" -ForegroundColor Cyan
    $tree = & cargo tree @CargoTreeArgs
    if ($LASTEXITCODE -ne 0) {
        throw "cargo tree failed for $Label (exit code $LASTEXITCODE)"
    }
    $forbidden = $tree | Select-String -Pattern '\b(moxcms|lcms2-sys|lcms2)\b'
    if ($forbidden) {
        throw "Forbidden CMM dependency found in ${Label}: $($forbidden -join '; ')"
    }
}

function Get-SparseIndexUrl {
    param([Parameter(Mandatory)][string]$CrateName)
    $lower = $CrateName.ToLowerInvariant()
    switch ($lower.Length) {
        1 { return "https://index.crates.io/1/$lower" }
        2 { return "https://index.crates.io/2/$lower" }
        3 {
            $p1 = $lower.Substring(0, 1)
            return "https://index.crates.io/3/$p1/$lower"
        }
        default {
            $p1 = $lower.Substring(0, 2)
            $p2 = $lower.Substring(2, 2)
            return "https://index.crates.io/$p1/$p2/$lower"
        }
    }
}

function Test-CrateVersionPublished {
    param(
        [Parameter(Mandatory)][string]$CrateName,
        [Parameter(Mandatory)][string]$Version
    )
    $url = Get-SparseIndexUrl -CrateName $CrateName
    try {
        $resp = Invoke-WebRequest -Uri $url -UseBasicParsing -Headers @{ 'User-Agent' = 'exprim-publish-script/0.5.0' } -TimeoutSec 15
        if ($resp.StatusCode -ne 200 -or [string]::IsNullOrWhiteSpace($resp.Content)) {
            return $false
        }
        foreach ($line in ($resp.Content -split "`r?`n")) {
            if ([string]::IsNullOrWhiteSpace($line)) { continue }
            $entry = $line | ConvertFrom-Json
            if ($entry.vers -eq $Version) {
                return $true
            }
        }
        return $false
    } catch {
        $statusCode = $null
        if ($_.Exception.Response -and $_.Exception.Response.StatusCode) {
            $statusCode = [int]$_.Exception.Response.StatusCode
        }
        if ($statusCode -eq 404) {
            return $false
        }
        Write-Warning "Sparse-index lookup for ${CrateName}@${Version} ($url) encountered a transient error: $($_.Exception.Message)"
        return $false
    }
}

function Wait-CrateVersionIndexed {
    param(
        [Parameter(Mandatory)][string]$CrateName,
        [Parameter(Mandatory)][string]$Version,
        [Parameter(Mandatory)][int]$TimeoutSeconds
    )
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if (Test-CrateVersionPublished -CrateName $CrateName -Version $Version) {
            Write-Host "    [ok] ${CrateName}@${Version} is visible in crates.io sparse index." -ForegroundColor Green
            return
        }
        Start-Sleep -Seconds 5
    }
    throw "Timed out after ${TimeoutSeconds}s waiting for ${CrateName}@${Version} to appear in crates.io sparse index."
}

$plan = @(
    [PSCustomObject]@{
        Tier            = 1
        Name            = 'jp2lam'
        ExpectedVersion = '0.5.0'
        Manifest        = 'codecs/jp2lam/Cargo.toml'
        PackageArg      = 'jp2lam'
        HasLocalDeps    = $false
        Enabled         = $true
    },
    [PSCustomObject]@{
        Tier            = 1
        Name            = 'jbig2enc-rust'
        ExpectedVersion = '0.6.4'
        Manifest        = 'codecs/jbig2enc-rust/Cargo.toml'
        PackageArg      = 'jbig2enc-rust'
        HasLocalDeps    = $false
        Enabled         = $true
    },
    [PSCustomObject]@{
        Tier            = 1
        Name            = 'jbig2enc-ffi'
        ExpectedVersion = '0.1.0'
        Manifest        = 'codecs/jbig2enc-rust/ffi/Cargo.toml'
        WorkspaceCargo  = 'codecs/jbig2enc-rust/Cargo.toml'
        PackageArg      = 'jbig2enc-ffi'
        HasLocalDeps    = $true
        Enabled         = (-not $SkipJbig2Ffi)
    },
    [PSCustomObject]@{
        Tier            = 2
        Name            = 'exprim-color'
        ExpectedVersion = '0.5.0'
        Manifest        = 'crates/exprim-color/Cargo.toml'
        WorkspaceCargo  = 'Cargo.toml'
        PackageArg      = 'exprim-color'
        HasLocalDeps    = $false
        Enabled         = $true
    },
    [PSCustomObject]@{
        Tier            = 2
        Name            = 'exprim-core'
        ExpectedVersion = '0.5.0'
        Manifest        = 'crates/exprim-core/Cargo.toml'
        WorkspaceCargo  = 'Cargo.toml'
        PackageArg      = 'exprim-core'
        HasLocalDeps    = $true
        Enabled         = $true
    },
    [PSCustomObject]@{
        Tier            = 3
        Name            = 'exprim-ink'
        ExpectedVersion = '0.5.0'
        Manifest        = 'crates/exprim-ink/Cargo.toml'
        WorkspaceCargo  = 'Cargo.toml'
        PackageArg      = 'exprim-ink'
        HasLocalDeps    = $true
        Enabled         = $true
    },
    [PSCustomObject]@{
        Tier            = 3
        Name            = 'exprim-prepress'
        ExpectedVersion = '0.5.0'
        Manifest        = 'crates/exprim-prepress/Cargo.toml'
        WorkspaceCargo  = 'Cargo.toml'
        PackageArg      = 'exprim-prepress'
        HasLocalDeps    = $true
        Enabled         = $true
    },
    [PSCustomObject]@{
        Tier            = 4
        Name            = 'exprim'
        ExpectedVersion = '0.5.0'
        Manifest        = 'Cargo.toml'
        WorkspaceCargo  = 'Cargo.toml'
        PackageArg      = 'exprim'
        HasLocalDeps    = $true
        Enabled         = $true
    },
    [PSCustomObject]@{
        Tier            = 5
        Name            = 'exprim-ffi'
        ExpectedVersion = '0.5.0'
        Manifest        = 'crates/exprim-ffi/Cargo.toml'
        WorkspaceCargo  = 'Cargo.toml'
        PackageArg      = 'exprim-ffi'
        HasLocalDeps    = $true
        Enabled         = (-not $SkipExprimFfi)
    }
) | Where-Object { $_.Enabled }

if (-not [string]::IsNullOrWhiteSpace($StartFrom)) {
    $idx = -1
    for ($i = 0; $i -lt $plan.Count; $i++) {
        if ($plan[$i].Name -eq $StartFrom) {
            $idx = $i
            break
        }
    }
    if ($idx -lt 0) {
        $valid = ($plan | ForEach-Object { $_.Name }) -join ', '
        throw "Unknown -StartFrom crate '$StartFrom'. Enabled crates: $valid"
    }
    $plan = @($plan[$idx..($plan.Count - 1)])
}

Write-Host "============================================================" -ForegroundColor Yellow
Write-Host " exprim 0.5.0 Release Plan ($(if ($ListOnly) { 'LIST-ONLY' } elseif ($DryRun) { 'DRY-RUN' } else { 'LIVE PUBLISH' }))" -ForegroundColor Yellow
Write-Host "============================================================" -ForegroundColor Yellow
foreach ($item in $plan) {
    $manifestFull = Join-Path $root $item.Manifest
    $actualVersion = Get-ManifestVersion -ManifestPath $manifestFull
    if ($actualVersion -ne $item.ExpectedVersion) {
        throw "Version mismatch in $($item.Manifest): expected $($item.ExpectedVersion), found $actualVersion"
    }
    Write-Host ("  [Tier {0}] {1,-16} v{2,-8} ({3})" -f $item.Tier, $item.Name, $actualVersion, $item.Manifest)
}

if (-not $AllowDirty) {
    Assert-CleanGitTree
}

if (-not $SkipPreflight -and -not $ListOnly) {
    Assert-ZeroForeignCmm -Label 'exprim (default)' -CargoTreeArgs @('-p', 'exprim')
    Assert-ZeroForeignCmm -Label 'exprim (--features full)' -CargoTreeArgs @('-p', 'exprim', '--features', 'full')
    Assert-ZeroForeignCmm -Label 'exprim-ffi' -CargoTreeArgs @('-p', 'exprim-ffi')
    Invoke-Checked 'Flat control-flow gate (published workspaces)' {
        python tools/check-control-flow.py root jp2lam jbig2enc jbig2enc-ffi
    }
    if (Get-Command -Name 'akr' -ErrorAction SilentlyContinue) {
        Invoke-Checked 'AKR ledger validation (akr check)' { akr check }
    }
}

# Audit every package's file allowlist before touching crates.io
foreach ($item in $plan) {
    $cargoToml = if ($item.PSObject.Properties['WorkspaceCargo'] -and $item.WorkspaceCargo) {
        Join-Path $root $item.WorkspaceCargo
    } else {
        Join-Path $root $item.Manifest
    }
    $pkgListArgs = @('package', '--manifest-path', $cargoToml, '-p', $item.PackageArg, '--list')
    if ($AllowDirty) {
        $pkgListArgs += '--allow-dirty'
    }

    Write-Host "==> Auditing packaged file list: $($item.Name)@$($item.ExpectedVersion)" -ForegroundColor Cyan
    $files = & cargo @pkgListArgs
    if ($LASTEXITCODE -ne 0) {
        throw "cargo package --list failed for $($item.Name) (exit code $LASTEXITCODE)"
    }
    if ($files.Count -eq 0) {
        throw "cargo package --list returned 0 files for $($item.Name)"
    }

    $suspicious = $files | Where-Object { $_ -match '\.(rs\.bk|pdb|local\.json)$' -or $_ -match '(^|/)(dev-notes|\.akr|\.agent|corpus)/' }
    if ($suspicious) {
        throw "Forbidden/private path leaked into $($item.Name) package list: $($suspicious -join ', ')"
    }
    Write-Host ("    {0} files allowlisted." -f $files.Count) -ForegroundColor DarkGray
    if ($ListOnly) {
        $files | ForEach-Object { Write-Host "      $_" }
    }
}

if ($ListOnly) {
    Write-Host "List-only audit completed successfully." -ForegroundColor Green
    exit 0
}

foreach ($item in $plan) {
    $cargoToml = if ($item.PSObject.Properties['WorkspaceCargo'] -and $item.WorkspaceCargo) {
        Join-Path $root $item.WorkspaceCargo
    } else {
        Join-Path $root $item.Manifest
    }

    if ($DryRun) {
        # Leaf crates with all dependencies already on crates.io get a full compile-verified dry-run.
        # Downstream crates whose sibling version is not on crates.io yet fall
        # back to an archive-only check. Cargo resolves registry dependencies
        # for lockfile generation even when verification is disabled.
        $canVerifyAgainstRegistry = (-not $item.HasLocalDeps)
        if ($item.Name -eq 'exprim-core') {
            $canVerifyAgainstRegistry = (Test-CrateVersionPublished -CrateName 'jp2lam' -Version '0.5.0') -and
                                        (Test-CrateVersionPublished -CrateName 'jbig2enc-rust' -Version '0.6.4')
        } elseif ($item.Name -eq 'jbig2enc-ffi') {
            $canVerifyAgainstRegistry = (Test-CrateVersionPublished -CrateName 'jbig2enc-rust' -Version '0.6.4')
        } elseif ($item.Name -eq 'exprim-ink') {
            $canVerifyAgainstRegistry = (Test-CrateVersionPublished -CrateName 'exprim-color' -Version '0.5.0')
        } elseif ($item.Name -eq 'exprim-prepress') {
            $canVerifyAgainstRegistry = (Test-CrateVersionPublished -CrateName 'exprim-core' -Version '0.5.0') -and
                                        (Test-CrateVersionPublished -CrateName 'exprim-color' -Version '0.5.0') -and
                                        (Test-CrateVersionPublished -CrateName 'jp2lam' -Version '0.5.0')
        } elseif ($item.Name -eq 'exprim') {
            $canVerifyAgainstRegistry = (Test-CrateVersionPublished -CrateName 'jp2lam' -Version '0.5.0') -and
                                        (Test-CrateVersionPublished -CrateName 'exprim-core' -Version '0.5.0') -and
                                        (Test-CrateVersionPublished -CrateName 'exprim-color' -Version '0.5.0') -and
                                        (Test-CrateVersionPublished -CrateName 'exprim-ink' -Version '0.5.0') -and
                                        (Test-CrateVersionPublished -CrateName 'exprim-prepress' -Version '0.5.0')
        } elseif ($item.Name -eq 'exprim-ffi') {
            $canVerifyAgainstRegistry = (Test-CrateVersionPublished -CrateName 'jp2lam' -Version '0.5.0') -and
                                        (Test-CrateVersionPublished -CrateName 'exprim' -Version '0.5.0')
        }

        $dryArgs = @('package', '--manifest-path', $cargoToml, '-p', $item.PackageArg)
        if (-not $canVerifyAgainstRegistry) {
            $dryArgs += @('--no-verify', '--exclude-lockfile')
        }
        if ($AllowDirty) {
            $dryArgs += '--allow-dirty'
        }
        $modeNote = if ($canVerifyAgainstRegistry) { 'full registry compile-verify' } else { 'archive assembly with unpublished dependencies' }
        Invoke-Checked "Dry-run package $($item.Name)@$($item.ExpectedVersion) [$modeNote]" {
            cargo @dryArgs
        }
        continue
    }

    if (Test-CrateVersionPublished -CrateName $item.Name -Version $item.ExpectedVersion) {
        Write-Host "==> [skip] $($item.Name)@$($item.ExpectedVersion) is already published on crates.io." -ForegroundColor Yellow
        continue
    }

    Invoke-Checked "Publishing $($item.Name)@$($item.ExpectedVersion)" {
        cargo publish --manifest-path $cargoToml -p $item.PackageArg
    }

    Wait-CrateVersionIndexed -CrateName $item.Name -Version $item.ExpectedVersion -TimeoutSeconds $IndexTimeoutSeconds
}

if ($DryRun) {
    Write-Host "Dry-run packaging completed for all $($plan.Count) crates. No packages were uploaded." -ForegroundColor Green
} else {
    Write-Host "Successfully published all $($plan.Count) crates for exprim 0.5.0!" -ForegroundColor Green
}
