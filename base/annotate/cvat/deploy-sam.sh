#!/usr/bin/env bash
# 클릭 AI(SAM)를 CVAT의 nuclio에 올린다 (README). 집 PC의 WSL Ubuntu에서 CVAT 폴더를 주고 돌린다:
#   bash deploy-sam.sh /mnt/c/Users/<이름>/cvat
# CVAT의 serverless/deploy_gpu.sh가 하는 일을 SAM 하나에 하되, 설정은 이 폴더의 sam-gpu.yaml을 쓴다.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cvat="${1:?CVAT 폴더를 주세요 (예: /mnt/c/Users/<이름>/cvat)}"
func="$cvat/serverless/pytorch/facebookresearch/sam/nuclio"

[ -f "$func/main.py" ] || { echo "SAM 함수 폴더가 없다: $func" >&2; exit 1; }
nuctl version | grep -q "Label: 1.16.3," || { echo "nuctl이 1.16.3이 아니다 (CVAT v2.84.0의 nuclio 판)" >&2; exit 1; }

nuctl get project cvat --platform local >/dev/null 2>&1 || nuctl create project cvat --platform local
nuctl deploy --project-name cvat --path "$func" --file "$here/sam-gpu.yaml" --platform local \
    --env CVAT_FUNCTIONS_REDIS_HOST=cvat_redis_ondisk \
    --env CVAT_FUNCTIONS_REDIS_PORT=6666 \
    --platform-config '{"attributes": {"network": "cvat_cvat"}}'
nuctl get function --platform local
