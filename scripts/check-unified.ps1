param(
    [switch]$RequireDesktop,
    [switch]$RequireCCompiler
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $root

function Invoke-Checked {
    param(
        [string]$Label,
        [scriptblock]$Action
    )
    Write-Output "==> $Label"
    & $Action
    if ($LASTEXITCODE -ne 0) {
        throw "$Label failed with exit code $LASTEXITCODE"
    }
}

function Assert-ZeroForeignCmm {
    param(
        [string]$Label,
        [string[]]$CargoTreeArgs
    )
    Write-Output "==> Dependency audit ($Label): zero moxcms & zero lcms2-sys"
    $tree = & cargo tree @CargoTreeArgs
    if ($LASTEXITCODE -ne 0) {
        throw "cargo tree failed for $Label (exit code $LASTEXITCODE)"
    }
    $forbidden = $tree | Select-String -Pattern '\b(moxcms|lcms2-sys|lcms2)\b'
    if ($forbidden) {
        throw "Forbidden CMM dependency found in ${Label}: $($forbidden -join '; ')"
    }
}

function Find-VsVars64 {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (!(Test-Path -LiteralPath $vswhere)) {
        return $null
    }
    $vsInstall = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($vsInstall)) {
        return $null
    }
    $vcvars = Join-Path $vsInstall.Trim() 'VC\Auxiliary\Build\vcvars64.bat'
    if (Test-Path -LiteralPath $vcvars) {
        return $vcvars
    }
    return $null
}

function Find-ReferenceFile {
    param([string]$RelativePath)
    $candidates = @()
    if (-not [string]::IsNullOrWhiteSpace($env:EXPRIM_REFERENCE_DATA)) {
        $candidates += (Join-Path $env:EXPRIM_REFERENCE_DATA $RelativePath)
    }
    $candidates += (Join-Path $root (Join-Path 'reference-data' $RelativePath))
    $candidates += (Join-Path $root (Join-Path '..\color-print-project\reference-data' $RelativePath))
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate) {
            return (Resolve-Path -LiteralPath $candidate).Path
        }
    }
    return $null
}

function Compile-CProgram {
    param(
        [string]$Compiler,
        [string]$CompilerKind,
        [string]$VsVars,
        [string]$IncludeDir,
        [string]$SourcePath,
        [string]$ExePath,
        [string]$ObjPath,
        [string]$DebugDir,
        [bool]$IsWin
    )

    $importLib = Join-Path $DebugDir 'exprim_ffi.dll.lib'
    $gnuImportLib = Join-Path $DebugDir 'libexprim_ffi.dll.a'
    $dllPath = Join-Path $DebugDir 'exprim_ffi.dll'

    if ($CompilerKind -eq 'cl') {
        if (!(Test-Path -LiteralPath $importLib)) {
            throw "Expected import library not found: $importLib"
        }
        if ($VsVars) {
            $cmd = "call `"$VsVars`" >nul && cl /nologo /std:c11 /W4 /WX /D_CRT_SECURE_NO_WARNINGS /I `"$IncludeDir`" `"$SourcePath`" `"/Fe:$ExePath`" `"/Fo:$ObjPath`" /link `"$importLib`""
            & cmd.exe /d /s /c $cmd
        } else {
            & $Compiler /nologo /std:c11 /W4 /WX /D_CRT_SECURE_NO_WARNINGS /I "$IncludeDir" "$SourcePath" "/Fe:$ExePath" "/Fo:$ObjPath" /link "$importLib"
        }
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } elseif ($IsWin) {
        if ($CompilerKind -eq 'gcc') {
            $linkArg = if (Test-Path -LiteralPath $gnuImportLib) { $gnuImportLib } elseif (Test-Path -LiteralPath $dllPath) { $dllPath } elseif (Test-Path -LiteralPath $importLib) { $importLib } else { throw "No exprim_ffi library found in $DebugDir" }
        } else {
            $linkArg = if (Test-Path -LiteralPath $importLib) { $importLib } elseif (Test-Path -LiteralPath $dllPath) { $dllPath } else { throw "No exprim_ffi library found in $DebugDir" }
        }
        & $Compiler -std=c11 -Wall -Wextra -Werror -I "$IncludeDir" "$SourcePath" "$linkArg" -lm -o "$ExePath"
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } else {
        & $Compiler -std=c11 -Wall -Wextra -Werror -I "$IncludeDir" "$SourcePath" -L "$DebugDir" -lexprim_ffi "-Wl,-rpath,$DebugDir" -lm -o "$ExePath"
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

# 1. Formatting
Invoke-Checked 'cargo fmt --check (workspace)' { cargo fmt --all --check }

# 2. Zero-moxcms & zero-lcms2-sys dependency audits
Assert-ZeroForeignCmm -Label 'exprim (default)' -CargoTreeArgs @('-p', 'exprim')
Assert-ZeroForeignCmm -Label 'exprim (--features full)' -CargoTreeArgs @('-p', 'exprim', '--features', 'full')
Assert-ZeroForeignCmm -Label 'exprim-ffi' -CargoTreeArgs @('-p', 'exprim-ffi')
Assert-ZeroForeignCmm -Label 'exprim-cli' -CargoTreeArgs @('-p', 'exprim-cli')

$liminalkit = Join-Path $root '..\liminalkit\crates\liminalkit'
$hasLiminalKit = Test-Path -LiteralPath $liminalkit
if ($hasLiminalKit) {
    Assert-ZeroForeignCmm -Label 'apps/exprim-review' -CargoTreeArgs @('--manifest-path', 'apps/exprim-review/Cargo.toml')
}

# 3. Clippy (-D warnings)
Invoke-Checked 'cargo clippy (exprim-{color,ink,prepress,ffi,cli})' {
    cargo clippy -p exprim-color -p exprim-ink -p exprim-prepress -p exprim-ffi -p exprim-cli --all-targets --no-deps -- -D warnings
}
Invoke-Checked 'cargo clippy (exprim --features full --lib --test unified_facade)' {
    cargo clippy -p exprim --features full --lib --test unified_facade --no-deps -- -D warnings
}

# 4. Workspace tests (default + full/oracle features)
Invoke-Checked 'cargo test --workspace' {
    cargo test --workspace
}
Invoke-Checked 'cargo test (exprim --features full --test unified_facade)' {
    cargo test -p exprim --features full --test unified_facade
}
Invoke-Checked 'cargo test (exprim-{color,ink,prepress,ffi,cli} --all-features)' {
    cargo test -p exprim-color -p exprim-ink -p exprim-prepress -p exprim-ffi -p exprim-cli --all-features
}

# 5. Standalone desktop app (apps/exprim-review)
if ($hasLiminalKit) {
    Invoke-Checked 'cargo fmt --check (apps/exprim-review)' {
        cargo fmt --manifest-path apps/exprim-review/Cargo.toml --check
    }
    Invoke-Checked 'cargo clippy (apps/exprim-review)' {
        cargo clippy --manifest-path apps/exprim-review/Cargo.toml --all-targets -- -D warnings
    }
    Invoke-Checked 'cargo test (apps/exprim-review)' {
        cargo test --manifest-path apps/exprim-review/Cargo.toml
    }
} elseif ($RequireDesktop) {
    Write-Error "Sibling LiminalKit checkout not found at $liminalkit"
    exit 1
} else {
    Write-Output "Skipping apps/exprim-review check (sibling LiminalKit checkout not present)"
}

# 6. C11 consumer parity (preflight.c + handles_unified.c)
$isWin = [System.Environment]::OSVersion.Platform -eq [System.PlatformID]::Win32NT
$compiler = $null
$compilerKind = $null
$vsVars = $null
foreach ($candidate in @('cl', 'clang', 'gcc')) {
    $found = Get-Command -Name $candidate -ErrorAction SilentlyContinue
    if ($null -ne $found) {
        $compiler = $found.Source
        $compilerKind = $candidate
        break
    }
}
if ($null -eq $compiler -and $isWin) {
    $vsVars = Find-VsVars64
    if ($vsVars) {
        $compiler = 'cl'
        $compilerKind = 'cl'
    }
}

if ($null -eq $compiler) {
    $note = 'No C compiler (cl, clang, or gcc) found on PATH; skipping native C11 parity check.'
    if ($RequireCCompiler) {
        Write-Error $note
        exit 1
    }
    Write-Output $note
    Write-Output 'check-unified.ps1 PASSED (without C11 consumer build)'
    exit 0
}

$fixtureFull = Join-Path $root 'crates\exprim-prepress\tests\fixtures\analytical-plates.pdf'
if (!(Test-Path -LiteralPath $fixtureFull)) {
    throw "Analytical fixture not found: $fixtureFull"
}
$pressIccFull = Find-ReferenceFile -RelativePath 'PSOcoated_v3.icc'

Invoke-Checked 'cargo build -p exprim-ffi (cdylib + import lib)' {
    cargo build -p exprim-ffi
}

$targetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $root 'target' }
$debugDir = Join-Path $targetDir 'debug'
$ffiDir = Join-Path $root 'crates\exprim-ffi'
$includeDir = Join-Path $ffiDir 'include'

$tempDir = Join-Path ([System.IO.Path]::GetTempPath()) ("exprim-unified-c11-" + [System.Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tempDir | Out-Null

try {
    $cJson = Join-Path $tempDir 'c-preflight.json'
    $preflightSource = Join-Path (Join-Path $ffiDir 'tests') 'preflight.c'
    $preflightExe = Join-Path $tempDir $(if ($isWin) { 'preflight.exe' } else { 'preflight' })
    $preflightObj = Join-Path $tempDir 'preflight.obj'

    $unifiedSource = Join-Path (Join-Path $ffiDir 'tests') 'handles_unified.c'
    $unifiedExe = Join-Path $tempDir $(if ($isWin) { 'handles_unified.exe' } else { 'handles_unified' })
    $unifiedObj = Join-Path $tempDir 'handles_unified.obj'

    Write-Output "==> Compiling C11 consumers (preflight.c, handles_unified.c) with $compilerKind"
    Compile-CProgram -Compiler $compiler -CompilerKind $compilerKind -VsVars $vsVars -IncludeDir $includeDir -SourcePath $preflightSource -ExePath $preflightExe -ObjPath $preflightObj -DebugDir $debugDir -IsWin $isWin
    Compile-CProgram -Compiler $compiler -CompilerKind $compilerKind -VsVars $vsVars -IncludeDir $includeDir -SourcePath $unifiedSource -ExePath $unifiedExe -ObjPath $unifiedObj -DebugDir $debugDir -IsWin $isWin

    $previousPath = $env:PATH
    try {
        if ($isWin) {
            $env:PATH = "$debugDir;$previousPath"
        }
        Invoke-Checked 'C11 preflight.c (--dump-preflight)' { & $preflightExe $fixtureFull --dump-preflight $cJson }
        $cBytes = [System.IO.File]::ReadAllBytes($cJson)
        if ($cBytes.Length -eq 0) {
            throw 'preflight.c produced empty preflight JSON output'
        }
        Invoke-Checked 'C11 preflight.c (full contract)' { & $preflightExe $fixtureFull }

        if ($null -ne $pressIccFull) {
            Invoke-Checked 'C11 handles_unified.c (full unified handle + plate proof contract)' {
                & $unifiedExe $fixtureFull $pressIccFull
            }
        } else {
            Write-Output 'Skipping handles_unified.c runtime execution (PSOcoated_v3.icc not populated); C11 compile/link succeeded.'
        }
    } finally {
        $env:PATH = $previousPath
    }
} finally {
    if (Test-Path -LiteralPath $tempDir) {
        Remove-Item -LiteralPath $tempDir -Recurse -Force
    }
}

Write-Output "check-unified.ps1 PASSED (C11 consumers verified via $compilerKind)"
