#!/bin/bash
# One non-training session for Decisio-mini-4b-v1 on one RTX PRO 6000 (96 GB). Run as: bash gpu_session.sh WORKDIR
# Needs: Python 3.12, git, network, the files mini_measure.py beside this script. Writes everything under WORKDIR/out.
set -u
W=${1:?workdir}; mkdir -p "$W/out"; cd "$W"
S=$(date +%s)
git clone -q --depth 1 --branch v0.59.0 https://github.com/aminry/decisio decisio-src
cp decisio-src/docs -r docs
python3.12 -m venv v && . v/bin/activate
pip install -q "decisio[serve]==0.59.0" pillow
echo "install_s $(( $(date +%s) - S ))" > out/timing.txt
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv > out/gpu.txt
start() {  # $1 = log name, rest = flags
  L=$1; shift
  T=$(date +%s)
  nohup python -m decisio.serve.vllm_engine --base tachara-ai/Decisio-mini-4b-v1-calibrated --port 18000 "$@" > out/$L.log 2>&1 &
  echo $! > out/$L.pid
  for i in $(seq 1 360); do curl -sf http://127.0.0.1:18000/health > /dev/null && break; sleep 2; done
  echo "$L first_start_s $(( $(date +%s) - T ))" >> out/timing.txt
}
stop() { kill -TERM $(cat out/$1.pid); sleep 20; }
# 1. text server: first start with the download, then 500 texts of mixed length
start text
python mini_measure.py 18000 out/text.json --pictures 0
stop text
# 2. the same, restarted (the download is cached): start time without the download, the cache state of a second start
start restart
curl -s http://127.0.0.1:18000/health > out/restart_health.json
stop restart
# 3. images on: the cost of 1, 4 and 16 new 512 by 512 pictures
start images --images on
python mini_measure.py 18000 out/images.json --texts 20
stop images
nvidia-smi --query-gpu=name,memory.used --format=csv >> out/gpu.txt
echo "total_s $(( $(date +%s) - S ))" >> out/timing.txt
