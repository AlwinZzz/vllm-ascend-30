# Shared runtime environment for model-specific P/D service launchers.
# Usage: source ".../common_env.sh" <prefill|decode>
set -e -o pipefail

role=${1:?usage: source common_env.sh <prefill|decode>}
unset https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ftp_proxy FTP_PROXY LD_PRELOAD

default_nic_name() {
    awk '$2 == "00000000" { print $1; exit }' /proc/net/route
}

local_ip_for_nic() {
    python3 - "$1" <<'PY'
import fcntl
import socket
import struct
import sys

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
packed = struct.pack("256s", sys.argv[1].encode())
print(socket.inet_ntoa(fcntl.ioctl(sock, 0x8915, packed)[20:24]))
PY
}

nic_name=${NIC_NAME:-$(default_nic_name)}
local_ip=$(local_ip_for_nic "$nic_name") || exit 1

: "${MODEL_PATH:?set MODEL_PATH to the target weights}"
: "${DRAFT_MODEL_PATH:?set DRAFT_MODEL_PATH to the DSpark weights}"
: "${ASCEND_RT_VISIBLE_DEVICES:?missing leased devices}"

export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_HOST_IP=$local_ip
export VLLM_RPC_BASE_PATH="${PD_RPC_DIR:?use pd_smoke.sh}/$role"
mkdir -p "$VLLM_RPC_BASE_PATH"

export PYTHONHASHSEED=0
export VLLM_USE_FASTOKENS=1
export FASTOKENS_SEGMENT_CACHE=128
export MC_NUM_TCP_IO_THREADS=8

export HCCL_IF_IP=$local_ip
export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
export HCCL_SOCKET_IFNAME=$nic_name
export GLOO_SOCKET_IFNAME=$nic_name
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export TASK_QUEUE_ENABLE=1

mooncake_lib=$(python3 -c 'import sysconfig; print(sysconfig.get_path("platlib") + "/mooncake")')
export LD_LIBRARY_PATH="${mooncake_lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

custom_opp=${ASCEND_HOME_PATH:-}/opp/vendors/customize
if [[ -d $custom_opp && ":${ASCEND_CUSTOM_OPP_PATH:-}:" != *":$custom_opp:"* ]]; then
    export ASCEND_CUSTOM_OPP_PATH="${ASCEND_CUSTOM_OPP_PATH:+$ASCEND_CUSTOM_OPP_PATH:}${custom_opp}"
fi
