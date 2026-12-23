#!/usr/bin/env bash
# SAIL runtime setup for each worker of the extended hardware matrix.
set -euo pipefail
# The CPU runner must be able to read the worker-owned NAS directories.
umask 022
source /usr/local/PPU_SDK/envsetup.sh
export PCCL_HOME="${PCCL_HOME:-/usr/local/pccl}"
if [ -f "${PPU_HOME}/pccl/envsetup.sh" ]; then
    source "${PPU_HOME}/pccl/envsetup.sh"
fi
if [ -f "${PPU_HOME}/sailSHMEM/envsetup.sh" ]; then
    source "${PPU_HOME}/sailSHMEM/envsetup.sh"
fi
test -f "${PCCL_HOME}/lib/libpccl.so"
export HWLOC_COMPONENTS=-gl
MPI_INTERFACE=$(awk '$2 == "00000000" {print $1; exit}' /proc/net/route)
test -n "$MPI_INTERFACE"
export NCCL_SOCKET_IFNAME="$MPI_INTERFACE"
ulimit -l unlimited
ulimit -s 65536

cd "$SOURCE_DIR/output/test-artifact"
sha256sum -c SHA256SUMS
read -r wheel_sha256 _ < <(sha256sum ./*.whl)
test "$wheel_sha256" = "$EXPECTED_WHEEL_SHA256"
grep -Fx "commit=$MOONEP_REVISION" build-info.txt
grep -Fx "version=$BUILD_VERSION" build-info.txt
export PIP_INDEX_URL=https://download.t-head.cn/artifactory/api/pypi/pypi_index/simple/
python -m pip install pytest
python -m pip install --no-deps --no-index --force-reinstall ./moonep-*.whl

cd /tmp
python - "$NPROC_PER_NODE" <<'PY'
import sys
import moonep._C
import torch

assert torch.cuda.device_count() == int(sys.argv[1]), "visible PPU count differs from allocation"
PY
ppu-smi icn -s || true
