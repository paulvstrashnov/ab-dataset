#!/usr/bin/env bash
# Download and extract the dataset archive from S3.
# Usage: ./scripts/download.sh
set -euo pipefail

S3_URL="s3://dima-project/ab_dataset/data.tar.zst"
ENDPOINT="https://s3.cloud.ru"

echo "Downloading and extracting $S3_URL → data/ ..."
aws s3 cp "$S3_URL" - --endpoint-url "$ENDPOINT" | zstd -d | tar -xf -
echo "Done."
