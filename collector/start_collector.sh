#!/bin/bash
# 仅负责启动采集，轮转时间设为60秒，与Python后台线程配合
INTERFACE="ens33"
NFCAPD_PORT="9996"
OUTPUT_DIR="/tmp/nf_data"

mkdir -p $OUTPUT_DIR
killall nfcapd softflowd 2>/dev/null

echo "Starting nfcapd (Rotating every 60s)..."
nfcapd -D -l $OUTPUT_DIR -p $NFCAPD_PORT -t 60 -S 1 

echo "Starting softflowd..."
sudo softflowd -i $INTERFACE -v 5 -n 127.0.0.1:$NFCAPD_PORT -t maxlife=30

echo "采集已启动，Python将自动接管数据转换。"
