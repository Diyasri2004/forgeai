# Unattended finish: waits for the HR run, runs ship-spares, fills the README from the real results,
# then pushes everything to GitHub (branch base-code AND main).
# Run once from any PowerShell window:   powershell -ExecutionPolicy Bypass -File D:\forgeai\scripts\overnight.ps1
Set-Location (Split-Path $PSScriptRoot -Parent)
. .\.venv\Scripts\Activate.ps1
$who = @("-c", "user.name=Diya Srivastava", "-c", "user.email=ds8873@srmist.edu.in")

Write-Host "[1/4] waiting for the HR run to finish (runs\hr_policy\REPORT.md) ..."
$deadline = (Get-Date).AddMinutes(150)
while (-not (Test-Path runs\hr_policy\REPORT.md) -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 30 }

Write-Host "[2/4] ship-spares run"
for ($i = 1; $i -le 2; $i++) {
    python -m forgeai build --brief demos/ship_spares/brief.txt --docs demos/ship_spares/docs --out runs/ship_spares --requester-profile demos/ship_spares/requester_profile.txt --cases 24 --max-iter 2
    if (Test-Path runs\ship_spares\REPORT.md) { break }
    Write-Host "ship run did not finish, retrying once ..."
}

Write-Host "[3/4] filling README from the real results"
python scripts\finalize.py

Write-Host "[4/4] pushing to GitHub"
git add -A
git @who commit -m "Real demo runs (HR policy, ship-spares) and README results"
git push origin base-code
git checkout main
git pull origin main --no-edit
git @who merge base-code --allow-unrelated-histories -X theirs -m "Merge ForgeAI into main"
git push origin main
git checkout base-code
Write-Host "ALL DONE. Check https://github.com/Diyasri2004/forgeai"
