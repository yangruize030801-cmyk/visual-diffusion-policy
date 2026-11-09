import base64
import subprocess
from pathlib import Path

powershell = '/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe'
body = r'''
Add-Type @'
using System.Runtime.InteropServices;
public static class VisualStudyPower {
  [DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);
}
'@
$statePath = '\\wsl.localhost\Ubuntu-24.04\home\yrz\lift_transport_visual\keepawake.json'
try {
    $result = [VisualStudyPower]::SetThreadExecutionState([uint32]2147483649)
    @{ pid=$PID; started=(Get-Date).ToString('o'); active=($result -ne 0); scope='Prevent idle sleep while lift-transport-visual tmux session exists; display may sleep.' } | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding UTF8
    while ($true) {
        Start-Sleep -Seconds 45
        & wsl.exe -d Ubuntu-24.04 -u yrz -- tmux has-session -t lift-transport-visual 2>$null
        if ($LASTEXITCODE -ne 0) { break }
    }
} finally {
    [void][VisualStudyPower]::SetThreadExecutionState([uint32]2147483648)
    @{ pid=$PID; stopped=(Get-Date).ToString('o'); active=$false } | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding UTF8
}
'''
encoded = base64.b64encode(body.encode('utf-16le')).decode()
launch = "$p = Start-Process powershell.exe -WindowStyle Hidden -ArgumentList @('-NoProfile','-NonInteractive','-EncodedCommand','" + encoded + "') -PassThru; Write-Output ('WINDOWS_KEEP_AWAKE_PID=' + $p.Id)"
subprocess.run([powershell,'-NoProfile','-NonInteractive','-EncodedCommand',base64.b64encode(launch.encode('utf-16le')).decode()], check=True)
