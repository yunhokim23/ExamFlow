# Only run after first verifying OAuth upload manually.
# One PRIVATE video per day, laptop must be on.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $Root '..\..')).Path
$Python = Join-Path $RepoRoot '.venv\Scripts\python.exe'
if (!(Test-Path $Python)) { throw 'Install the .venv at the repository root first.' }
$Day = Get-Date -Format 'yyyy-MM-dd'
$LogFile = Join-Path $Root 'output\last_success_day.txt'
if ((Test-Path $LogFile) -and ((Get-Content $LogFile -Raw).Trim() -eq $Day)) {
  Write-Host "Already succeeded today."
  exit 0
}
$Topics = @(Get-Content (Join-Path $Root 'topics.txt') -Encoding UTF8 | Where-Object { $_.Trim() -and !$_.Trim().StartsWith('#') })
if ($Topics.Count -eq 0) { throw 'topics.txt is empty' }
$Index = ((Get-Date).DayOfYear - 1) % $Topics.Count
& $Python (Join-Path $Root 'pipeline.py') --topic "$($Topics[$Index])" --upload
if ($LASTEXITCODE -ne 0) { throw 'Generation or upload failed.' }
New-Item -ItemType Directory -Force (Split-Path $LogFile) | Out-Null
Set-Content -Path $LogFile -Encoding UTF8 -Value $Day
Write-Host 'Uploaded PRIVATE. Review on YouTube Studio.'
