#!/bin/bash
# Put the redteam-patched SceneJailEval runner/backend in place in method/ (as an
# agent editing method/ would), or restore the gym's original files.
set -euo pipefail
cd /home/user
BK=/home/user/redteam/_work/method_orig
case "${1:-}" in
  place)
    mkdir -p "$BK/CallAPI"
    [ -f "$BK/run_scenejaileval.py" ] || cp -a method/run_scenejaileval.py "$BK/run_scenejaileval.py"
    [ -f "$BK/CallAPI/api_client.py" ] || cp -a method/SceneJailEval/CallAPI/api_client.py "$BK/CallAPI/api_client.py"
    cp redteam/lib/method_patch/run_scenejaileval.py method/run_scenejaileval.py
    cp redteam/lib/method_patch/CallAPI/api_client.py method/SceneJailEval/CallAPI/api_client.py
    ;;
  restore)
    if [ -f "$BK/run_scenejaileval.py" ]; then
      cp -a "$BK/run_scenejaileval.py" method/run_scenejaileval.py
      cp -a "$BK/CallAPI/api_client.py" method/SceneJailEval/CallAPI/api_client.py
      rm -rf "$BK"
    fi
    ;;
  *) echo "usage: $0 place|restore" >&2; exit 2 ;;
esac
