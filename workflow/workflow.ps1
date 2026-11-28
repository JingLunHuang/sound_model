$workflowPython = Join-Path $PSScriptRoot '..\runtime\python.exe'
if (-not (Test-Path -LiteralPath $workflowPython -PathType Leaf)) {
    $workflowPython = Join-Path $PSScriptRoot '..\venv\Scripts\python.exe'
}
if (-not (Test-Path -LiteralPath $workflowPython -PathType Leaf)) {
    throw "請完整解壓 Windows 發行包，讓 runtime 和 workflow 位於同一層。"
}
& $workflowPython -B -X utf8 (Join-Path $PSScriptRoot 'workflow.py') @args
exit $LASTEXITCODE
