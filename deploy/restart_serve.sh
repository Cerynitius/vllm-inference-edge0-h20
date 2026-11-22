#!/bin/bash
# restart_serve.sh: pause watchdog, stop the vLLM server by exact argv match, drop cache, relaunch with serve.env, unpause.
cd /root/autodl-tmp
touch watchdog.pause
srv() { ps -eo pid=,args= | awk '$2 ~ /python$/ && $3 ~ /\/bin\/vllm$/ && $4 == "serve" {print $1}'; }
eng() { ps -eo pid=,args= | awk '$2 == "VLLM::EngineCore" {print $1}'; }
P=$(srv); [ -n "$P" ] && kill -TERM $P
for i in $(seq 1 20); do [ -z "$(srv)$(eng)" ] && break; sleep 2; done
for p in $(srv) $(eng); do kill -KILL $p; done; sleep 3
[ -n "$(srv)$(eng)" ] && { echo "still running: $(srv) $(eng)"; exit 1; }
# one-shot GPU kernel benches while the server is down (no extra restart): prestart_hook.sh runs once
if [ -f prestart_hook.sh ]; then mv prestart_hook.sh prestart_hook.running; echo "== prestart hook $(date +%T)" >> prestart_hook.log; timeout 900 bash prestart_hook.running >> prestart_hook.log 2>&1; echo "== prestart hook done $(date +%T)" >> prestart_hook.log; mv prestart_hook.running prestart_hook.done.$(date +%H%M%S); fi
/root/miniconda3/bin/python dropcache.py
nvidia-smi --query-gpu=memory.used --format=csv,noheader
set -a; . ./serve.env; set +a
L=serve-$(date +%m%d-%H%M%S).log
nohup setsid ./serve_h20.sh > $L 2>&1 < /dev/null &
sleep 3; rm -f watchdog.pause
echo "launched -> $L (env: $(tr '\n' ' ' < serve.env))"
