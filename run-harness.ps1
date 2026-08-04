[CmdletBinding(PositionalBinding = $false)]
param(
    [switch]$Reinstall,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Args
)

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPath = Join-Path $projectRoot ".venv"
$pythonExe = Join-Path $venvPath "Scripts\\python.exe"

function Resolve-PythonCommand {
    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($pythonCmd) {
        return $pythonCmd.Source
    }

    $pyCmd = Get-Command py -ErrorAction SilentlyContinue
    if ($pyCmd) {
        return $pyCmd.Source
    }

    throw "No Python interpreter found in PATH. Install Python and retry."
}

$basePython = Resolve-PythonCommand

if (-not (Test-Path $pythonExe)) {
    & $basePython -m venv $venvPath
    if (-not $?) {
        throw "Failed to create virtual environment at $venvPath"
    }
}

if ($Reinstall) {
    & $pythonExe -m pip install -U pip
    if (-not $?) {
        throw "Failed to upgrade pip in venv."
    }

    & $pythonExe -m pip install -e $projectRoot
    if (-not $?) {
        throw "Failed to install harness package."
    }
}
else {
    & $pythonExe -c "import local_harness" 2>$null
    if (-not $?) {
        & $pythonExe -m pip install -U pip
        if (-not $?) {
            throw "Failed to upgrade pip in venv."
        }

        & $pythonExe -m pip install -e $projectRoot
        if (-not $?) {
            throw "Failed to install harness package."
        }
    }
}

& $pythonExe -m local_harness @Args

