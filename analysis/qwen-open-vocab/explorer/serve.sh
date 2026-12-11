#!/usr/bin/env bash
# Serve the lab-internal explorer on localhost only (crops and frames show family homes: never bind a public interface).
# This is a shared server and other people's pages use the 87xx ports, so take the first free port from 8840 up
# (or the one given) and print the tunnel command.
#   bash serve.sh [port]
cd "$(dirname "$0")"
p=${1:-8840}
while ss -ltn | grep -q ":$p "; do p=$((p+1)); done
echo "Qwen explorer on 127.0.0.1:$p"
echo "  laptop:  ssh -N -L $p:127.0.0.1:$p $(hostname)   then open http://127.0.0.1:$p/"
exec python3 -m http.server "$p" --bind 127.0.0.1
