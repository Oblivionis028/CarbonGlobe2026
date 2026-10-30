param([Parameter(Mandatory=$true)][string]$Suite)
$ErrorActionPreference = 'Stop'
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class V31WorkingSet {
 [DllImport("kernel32.dll", SetLastError=true)] public static extern IntPtr OpenProcess(uint access, bool inherit, uint pid);
 [DllImport("kernel32.dll", SetLastError=true)] public static extern bool CloseHandle(IntPtr handle);
 [DllImport("kernel32.dll", SetLastError=true)] public static extern bool SetProcessWorkingSetSizeEx(IntPtr process, UIntPtr minimum, UIntPtr maximum, uint flags);
}
'@
$v31Applied = @{}
$v31StatePath = Join-Path $Suite 'memory_guard_progress.json'
$v31QueuePath = Join-Path $Suite 'queue_state.json'
$v31Max = [uint64](5GB)
while ($true) {
    $v31Queue = Get-Content -LiteralPath $v31QueuePath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($v31Queue.status -in @('complete','failed')) { break }
    $v31Candidates = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object {
        $_.CommandLine -and $_.CommandLine.Contains('run_v31.py') -and $_.CommandLine.Contains($Suite)
    }
    foreach ($v31Candidate in $v31Candidates) {
        $v31Key = [string]$v31Candidate.ProcessId
        if ($v31Applied.ContainsKey($v31Key)) { continue }
        $v31Handle = [V31WorkingSet]::OpenProcess(0x500,$false,$v31Candidate.ProcessId)
        $v31Success = $false
        if ($v31Handle -ne [IntPtr]::Zero) {
            try { $v31Success = [V31WorkingSet]::SetProcessWorkingSetSizeEx($v31Handle,[UIntPtr]([uint64](64MB)),[UIntPtr]$v31Max,0x6) }
            finally { [void][V31WorkingSet]::CloseHandle($v31Handle) }
        }
        $v31Record = @{ host_pid=$v31Candidate.ProcessId; max_resident_GiB=5; applied=$v31Success; checked_at=(Get-Date).ToString('o'); changes_model_or_data=$false }
        $v31Applied[$v31Key] = $v31Record
        Write-Output ($v31Record | ConvertTo-Json -Compress)
    }
    $v31Memory = Get-CimInstance Win32_OperatingSystem
    $v31Snapshot = @{ updated_at=(Get-Date).ToString('o'); phase=$v31Queue.phase; free_physical_GiB=[math]::Round($v31Memory.FreePhysicalMemory*1KB/1GB,2); applied=@($v31Applied.Values); status='monitoring'; purpose='Bound resident mapped-file pages; no training configuration or data changes.' }
    $v31Temp = $v31StatePath+'.tmp'
    $v31Snapshot | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $v31Temp -Encoding UTF8
    Move-Item -LiteralPath $v31Temp -Destination $v31StatePath -Force
    Start-Sleep -Seconds 20
}
Write-Output ('Memory guard finished: '+$v31Queue.status)
