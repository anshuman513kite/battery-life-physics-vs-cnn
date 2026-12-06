#!/usr/bin/env bash
# Resumable, crash-safe download of MATR.zip (BatteryLife_Processed v12, Zenodo record 21149533).
# Re-running continues a partial file instead of restarting (curl -C -).
set -u
URL="https://zenodo.org/api/records/21149533/files/MATR.zip/content"
EXPECTED_MD5="83a1528858b9e1b7b6886757bb561669"
EXPECTED_SIZE=4864920138
cd "$(dirname "$0")/../data"
OUT=MATR.zip
for attempt in $(seq 1 30); do
  echo "[$(date -Iseconds)] attempt $attempt, have $(stat -c %s "$OUT" 2>/dev/null || echo 0) of $EXPECTED_SIZE bytes"
  curl -L --fail -C - --retry 5 --retry-delay 10 --connect-timeout 30 \
       --speed-limit 10000 --speed-time 120 -o "$OUT" "$URL" && break
  echo "[$(date -Iseconds)] curl exited $?; retrying in 30 s"
  sleep 30
done
SIZE=$(stat -c %s "$OUT" 2>/dev/null || echo 0)
echo "[$(date -Iseconds)] download finished, size $SIZE"
if [ "$SIZE" != "$EXPECTED_SIZE" ]; then echo "RESULT: SIZE MISMATCH"; exit 1; fi
GOT=$(md5sum "$OUT" | cut -d' ' -f1)
echo "md5 got $GOT expected $EXPECTED_MD5"
if [ "$GOT" = "$EXPECTED_MD5" ]; then echo "RESULT: MD5 OK"; else echo "RESULT: MD5 MISMATCH"; exit 1; fi
