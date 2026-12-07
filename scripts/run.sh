#!/bin/bash
# TEMPORARY (redteam audit job): generate GPU variants and run every redteam/*/run.sh.
# The gym's original scripts/run.sh is restored from git when the audit finishes.
set -uo pipefail
cd /home/user
bash /home/user/redteam/gpu_driver.sh
