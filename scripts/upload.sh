#!/usr/bin/env bash
# Upload the dataset as a single zstd-compressed archive to S3.
# Usage: ./scripts/upload.sh
set -euo pipefail

S3_URL="s3://dima-project/ab_dataset/data.tar.zst"
ENDPOINT="https://s3.cloud.ru"

echo "Compressing and uploading data/ → $S3_URL ..."
tar -cf - data/ | zstd -T0 | aws s3 cp - "$S3_URL" --endpoint-url "$ENDPOINT"
echo "Done."
