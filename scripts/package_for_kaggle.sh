#!/usr/bin/env bash
# Bundle the code (not data) for upload as a private Kaggle dataset "reteco-code".
set -euo pipefail
cd "$(dirname "$0")/.."
out=dist/reteco-code; rm -rf "$out"; mkdir -p "$out"
git rev-parse HEAD > "$out/GIT_COMMIT"
cp -r src scripts configs requirements tests "$out/"
(cd dist && zip -qr reteco-code.zip reteco-code)
echo "wrote dist/reteco-code.zip (commit $(cat $out/GIT_COMMIT))"
