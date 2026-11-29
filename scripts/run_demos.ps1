# Runs both full demonstrations with the model configured in .env, then the regression demo.
# Usage (PowerShell, from the repo root):   .\scripts\run_demos.ps1
$ErrorActionPreference = "Stop"

Write-Host "=== Demo 1: HR policy assistant (with prompt tournament) ==="
python -m forgeai build --brief demos/hr_policy/brief.txt --docs demos/hr_policy/docs `
    --out runs/hr_policy --requester-profile demos/hr_policy/requester_profile.txt --tournament 3

Write-Host "=== Demo 2: ship-spares procurement assistant (with token budget) ==="
python -m forgeai build --brief demos/ship_spares/brief.txt --docs demos/ship_spares/docs `
    --out runs/ship_spares --requester-profile demos/ship_spares/requester_profile.txt --max-tokens 1500000

Write-Host "=== Regression demo: HR documents changed ==="
python -m forgeai regress --run runs/hr_policy --docs demos/hr_policy/docs_v2 --out runs/hr_policy_regression

Write-Host "Done. Read runs/*/REPORT.md and runs/hr_policy_regression/REGRESSION.md"
