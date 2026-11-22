#!/bin/bash
# keep the :6006 gateway alive
cd /root/autodl-tmp
while true; do pgrep -f "python gateway.py" >/dev/null || nohup setsid /root/miniconda3/bin/python gateway.py >> gateway.out 2>&1 < /dev/null & sleep 30; done
