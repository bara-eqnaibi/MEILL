# Usage: .\set-username.ps1 YOUR_GITHUB_USERNAME
param([string]$Username)
if (-not $Username) { Write-Host "Usage: .\set-username.ps1 your-github-username"; exit 1 }
$targets = @("server.json", "README.md")
foreach ($t in $targets) {
  (Get-Content $t -Raw) -replace "bara-eqnaibi", $Username | Set-Content $t -NoNewline
}
Write-Host "Done. Review server.json, then commit & push."
