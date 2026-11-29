#!/usr/bin/env bash
set -e
python -m forgeai build --brief demos/hr_policy/brief.txt --docs demos/hr_policy/docs --out runs/hr_policy --requester-profile demos/hr_policy/requester_profile.txt --tournament 3
python -m forgeai build --brief demos/ship_spares/brief.txt --docs demos/ship_spares/docs --out runs/ship_spares --requester-profile demos/ship_spares/requester_profile.txt --max-tokens 1500000
python -m forgeai regress --run runs/hr_policy --docs demos/hr_policy/docs_v2 --out runs/hr_policy_regression
