#!/usr/bin/env bash
# Bundle the code (not data) as the private Kaggle dataset asifxzaman/reteco-code; creates or versions it.
set -euo pipefail
cd "$(dirname "$0")/.."
kaggle config view 2>/dev/null | grep -q "username: asifxzaman$" || { echo "stopped: sign in as asifxzaman first (kaggle auth login)"; exit 1; }
out=dist/reteco-code; rm -rf "$out"; mkdir -p "$out"
git rev-parse HEAD > "$out/GIT_COMMIT"
cp -r src scripts configs requirements "$out/"
find "$out" -name __pycache__ -prune -exec rm -rf {} +
cat > "$out/dataset-metadata.json" <<JSON
{"title": "reteco-code", "id": "asifxzaman/reteco-code", "licenses": [{"name": "other"}]}
JSON
if kaggle datasets status asifxzaman/reteco-code >/dev/null 2>&1; then
  kaggle datasets version -p "$out" -m "code $(cut -c1-7 $out/GIT_COMMIT)" --dir-mode tar
else
  kaggle datasets create -p "$out" --dir-mode tar
fi
