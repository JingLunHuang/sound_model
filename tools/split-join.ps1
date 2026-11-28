<#
.SYNOPSIS
    切分／合併超過 GitHub LFS 單檔 2 GB 上限的大型檔案。

.DESCRIPTION
    GitHub LFS 拒絕單檔超過 2 GB。本腳本把大檔切成固定大小的分割檔（預設 1900 MB），
    下載後再用 join 還原成原檔，並以 SHA256 驗證完整性。

    分割檔命名：<原檔名>.part001、.part002 …
    清單檔：<原檔名>.parts.json 記錄原檔大小、分割大小與 SHA256。

.EXAMPLE
    # 切分（在本機產生分割檔，原檔保留）
    .\tools\split-join.ps1 split -Path 'voice_model\base\pytorch_model.bin'

.EXAMPLE
    # 合併（clone 之後還原原檔）
    .\tools\split-join.ps1 join -Path 'voice_model\base\pytorch_model.bin'

.EXAMPLE
    # 一次合併仓库內所有分割檔
    .\tools\split-join.ps1 join-all
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet('split', 'join', 'join-all')]
    [string]$Action,

    [Parameter(Position = 1)]
    [string]$Path,

    [int]$PartSizeMB = 1900
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot

function Resolve-FullPath([string]$target) {
    if ([System.IO.Path]::IsPathRooted($target)) { return $target }
    return Join-Path $repoRoot $target
}

function Get-Sha256([string]$file) {
    return (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Split-File([string]$file, [int]$sizeMB) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "找不到檔案：$file" }
    $item = Get-Item -LiteralPath $file
    $chunk = [int64]$sizeMB * 1MB
    if ($item.Length -le $chunk) { throw "檔案未超過 $sizeMB MB，不需切分：$file" }

    $manifest = [ordered]@{
        file          = $item.Name
        size          = $item.Length
        part_size     = $chunk
        sha256        = (Get-Sha256 $file)
        parts         = @()
    }

    $source = [System.IO.File]::OpenRead($file)
    try {
        $buffer = New-Object byte[] (8MB)
        $index = 0
        while ($source.Position -lt $source.Length) {
            $index++
            $partName = '{0}.part{1:d3}' -f $item.Name, $index
            $partPath = Join-Path $item.DirectoryName $partName
            $remaining = [Math]::Min($chunk, $source.Length - $source.Position)
            $target = [System.IO.File]::Create($partPath)
            try {
                $written = 0L
                while ($written -lt $remaining) {
                    $want = [int][Math]::Min($buffer.Length, $remaining - $written)
                    $read = $source.Read($buffer, 0, $want)
                    if ($read -le 0) { throw "讀取中斷：$file" }
                    $target.Write($buffer, 0, $read)
                    $written += $read
                }
            } finally { $target.Dispose() }
            $manifest.parts += [ordered]@{ name = $partName; size = $remaining }
            Write-Host ('  {0}  {1:N0} MB' -f $partName, ($remaining / 1MB))
        }
    } finally { $source.Dispose() }

    $manifestPath = '{0}.parts.json' -f $file
    $manifest | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $manifestPath -Encoding utf8
    Write-Host ('已切分為 {0} 個分割檔，清單：{1}' -f $manifest.parts.Count, (Split-Path -Leaf $manifestPath))
    Write-Host '原檔保留不動；提交時請排除原檔，只提交分割檔與清單。'
}

function Join-File([string]$file) {
    $manifestPath = '{0}.parts.json' -f $file
    if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) { throw "找不到分割清單：$manifestPath" }
    $manifest = Get-Content -LiteralPath $manifestPath -Raw -Encoding utf8 | ConvertFrom-Json
    $directory = Split-Path -Parent $file

    if (Test-Path -LiteralPath $file -PathType Leaf) {
        $existing = Get-Item -LiteralPath $file
        if ($existing.Length -eq $manifest.size) {
            Write-Host ('已存在且大小相符，略過：{0}' -f (Split-Path -Leaf $file))
            return
        }
        throw "目標已存在但大小不符，請先自行處理：$file"
    }

    foreach ($part in $manifest.parts) {
        $partPath = Join-Path $directory $part.name
        if (-not (Test-Path -LiteralPath $partPath -PathType Leaf)) {
            throw "缺少分割檔：$part.name（若以 GIT_LFS_SKIP_SMUDGE 複製，請先執行 git lfs pull）"
        }
        if ((Get-Item -LiteralPath $partPath).Length -ne $part.size) { throw "分割檔大小不符：$part.name" }
    }

    $staged = '{0}.joining' -f $file
    $target = [System.IO.File]::Create($staged)
    try {
        $buffer = New-Object byte[] (8MB)
        foreach ($part in $manifest.parts) {
            $partPath = Join-Path $directory $part.name
            $source = [System.IO.File]::OpenRead($partPath)
            try {
                while (($read = $source.Read($buffer, 0, $buffer.Length)) -gt 0) { $target.Write($buffer, 0, $read) }
            } finally { $source.Dispose() }
            Write-Host ('  合併 {0}' -f $part.name)
        }
    } catch {
        $target.Dispose()
        if (Test-Path -LiteralPath $staged) { Remove-Item -LiteralPath $staged }
        throw
    }
    $target.Dispose()

    if ((Get-Item -LiteralPath $staged).Length -ne $manifest.size) {
        Remove-Item -LiteralPath $staged
        throw '合併後大小不符，已清除暫存檔。'
    }
    $actual = Get-Sha256 $staged
    if ($actual -ne $manifest.sha256) {
        Remove-Item -LiteralPath $staged
        throw "SHA256 不符，已清除暫存檔。預期 $($manifest.sha256)，實際 $actual"
    }
    Move-Item -LiteralPath $staged -Destination $file
    Write-Host ('已還原並通過 SHA256 驗證：{0}' -f $file)
}

function Join-All {
    $manifests = Get-ChildItem -LiteralPath $repoRoot -Recurse -File -Filter '*.parts.json' -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -notmatch '\\venv\\|\\\.git\\' }
    if (-not $manifests) { Write-Host '沒有需要合併的分割檔。'; return }
    foreach ($manifest in $manifests) {
        $original = $manifest.FullName.Substring(0, $manifest.FullName.Length - '.parts.json'.Length)
        Write-Host ('=== {0} ===' -f $original)
        Join-File $original
    }
}

switch ($Action) {
    'split' {
        if (-not $Path) { throw 'split 需要 -Path。' }
        Split-File (Resolve-FullPath $Path) $PartSizeMB
    }
    'join' {
        if (-not $Path) { throw 'join 需要 -Path。' }
        Join-File (Resolve-FullPath $Path)
    }
    'join-all' { Join-All }
}
