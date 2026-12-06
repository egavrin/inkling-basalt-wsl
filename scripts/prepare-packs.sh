#!/usr/bin/env bash
source "$(dirname -- "$0")/common.sh"
export INKLING_STATE="$STATE"
profile=${1:-caveling-step100}
requested=$profile
[[ $profile != caveling-step100 && $profile != pi && $profile != pi-preview ]] || profile=gsq
[[ $profile == gsq || $profile == mx8 || $profile == both ]] || { echo 'Expected caveling-step100, pi, pi-preview, gsq, mx8 or both' >&2; exit 2; }
python3 "$REPO/scripts/download.py" "$requested"
[[ $(git -C "$STATE/basalt" rev-parse 'HEAD^{tree}') == 0026804d2191e2c55ff7cb4d9eddfa122f4ac511 ]]
[[ -z $(git -C "$STATE/basalt" status --porcelain --untracked-files=no) ]]
mkdir -p "$STATE/models"
if [[ $profile != mx8 && ! -f $STATE/models/gsq-base.basalt ]]; then
    "$STATE/venv/bin/python" "$STATE/basalt/tools/convert/convert.py" \
        --gguf "$STATE/inputs/gsq/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf" \
        --sections-from "$STATE/inputs/mx8/Inkling-2-Mini-NVFP4-MX8.basalt" \
        --out "$STATE/models/gsq-base.basalt" --workers 1
fi
"$STATE/venv/bin/python" "$REPO/scripts/pack.py" build "$profile"

if [[ $requested == pi || $requested == pi-preview ]]; then
    "$STATE/venv/bin/python" "$REPO/scripts/pi-pack.py" build --profile "$requested"
fi

if [[ $requested == caveling-step100 ]]; then
    "$STATE/venv/bin/python" "$REPO/scripts/caveling-pack.py" build
fi
