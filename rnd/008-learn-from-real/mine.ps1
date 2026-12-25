# Lists (default) or stops (-Kill) only the processes this session started for 008 work:
#   SmolVLA training/drawing (vla_*), value-net fitting and twin games (extract.py, extract_fit.py, loop.sh, after.sh),
#   rehearsals (rehearse_many.py and what it launched under build/rehearse), checks (pytest, pyright) run from the workspace venv.
# It never touches the pipeline worker (horilab_pipeline), VS Code, the load monitor, or anything else.
param([switch]$Kill)
$pat = 'vla_look\.sh|vla_fit\.py|vla_tint_dev\.sh|vla_tint\.sh|vla_twin\.py|vla_again\.sh|extract\.py|extract_fit\.py|loop\.sh|after\.sh|rehearse_many\.py|build[\\/]rehearse|-m pytest|pyright|tools_env\.py|stack_env\.py|pairs\.py|track\.py'
$skip = 'horilab_pipeline|mine2?\.ps1|\.vscode|ms-python|load\.log'
$procs = Get-CimInstance Win32_Process
$mine = $procs | Where-Object { $_.CommandLine -and $_.CommandLine -match $pat -and $_.CommandLine -notmatch $skip }
$ids = New-Object System.Collections.Generic.HashSet[int]
foreach ($p in $mine) { [void]$ids.Add([int]$p.ProcessId) }
# children (any depth) of those: multiprocessing workers, the real python under a venv launcher
$grew = $true
while ($grew) {
    $grew = $false
    foreach ($p in $procs) {
        if (-not $ids.Contains([int]$p.ProcessId) -and $ids.Contains([int]$p.ParentProcessId) -and $p.Name -match 'python|bash|sleep|horilab|horibot|zenohd|node') {
            if ($p.CommandLine -and $p.CommandLine -match $skip) { continue }
            [void]$ids.Add([int]$p.ProcessId); $grew = $true
        }
    }
}
$all = $procs | Where-Object { $ids.Contains([int]$_.ProcessId) }
foreach ($p in $all) {
    $line = $p.CommandLine
    if ($line -and $line.Length -gt 170) { $line = $line.Substring(0, 170) }
    if ($line) { $line = $line -replace 'C:\\Users\\[^\\]+', 'C:\Users\<u>' -replace '/c/Users/[^/]+', '/c/Users/<u>' -replace '\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', '<addr>' }
    Write-Output ("{0} {1} {2}" -f $p.ProcessId, $p.Name, $line)
}
Write-Output ("count {0}" -f @($all).Count)
if ($Kill) {
    foreach ($p in $all) { try { Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop } catch {} }
    Start-Sleep -Seconds 2
    $left = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -and $_.CommandLine -match $pat -and $_.CommandLine -notmatch $skip }
    Write-Output ("left {0}" -f @($left).Count)
}
