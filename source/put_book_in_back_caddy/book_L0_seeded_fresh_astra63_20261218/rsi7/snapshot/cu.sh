source start.sh
export PYTHONPATH=$ASPIRE_REPO/src
exec "$ASPIRE_REPO/.venv-curobo/bin/python" -u "$@"
