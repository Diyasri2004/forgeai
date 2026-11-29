#!/usr/bin/env bash
# Offline smoke test of the whole pipeline with the mock backend (NOT a demo run).
set -e
export FORGE_BACKEND=mock
rm -rf /tmp/forge_mock && mkdir -p /tmp/forge_mock
python -m forgeai build --brief demos/hr_policy/brief.txt --docs demos/hr_policy/docs --out /tmp/forge_mock/hr --requester-profile demos/hr_policy/requester_profile.txt
python -m forgeai build --brief demos/ship_spares/brief.txt --docs demos/ship_spares/docs --out /tmp/forge_mock/ship --requester-profile demos/ship_spares/requester_profile.txt
