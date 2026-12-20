timeout -k 15 $(( $(date -ud "2026-12-18T23:06:12Z" +%s) - $(date +%s) )) $ASPIRE_REPO/.venv-curobo/bin/python -u plan.py > plan.tmp 2>&1 &
echo $! > plan.pid
