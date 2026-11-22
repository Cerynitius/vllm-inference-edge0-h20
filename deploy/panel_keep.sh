#!/bin/bash
# keep the :6008 read-only panel alive
cd /root/autodl-tmp/panel
while true; do pgrep -f "python panel.py" >/dev/null || nohup setsid /root/miniconda3/bin/python panel.py >> /root/autodl-tmp/panel.out 2>&1 < /dev/null & sleep 30; done
