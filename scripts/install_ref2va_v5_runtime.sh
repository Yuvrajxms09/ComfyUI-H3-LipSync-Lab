#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 /path/to/ComfyUI" >&2
  exit 2
fi

comfy_root="$(cd "$1" && pwd -P)"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
overlay_root="$repo_root/runtime/v5_h3_overlay"

if [[ ! -f "$comfy_root/comfyui_version.py" ]]; then
  echo "missing ComfyUI checkout: $comfy_root" >&2
  exit 1
fi

python3 - "$comfy_root/comfyui_version.py" <<'PY'
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text()
match = re.search(r'__version__\s*=\s*["\']([^"\']+)', text)
version = match.group(1) if match else None
if version != "0.39.0":
    raise SystemExit(
        f"expected ComfyUI 0.39.0, found {version!r}; refusing to install the V5 overlay"
    )
print(f"ComfyUI version verified: {version}")
PY

(cd "$overlay_root" && sha256sum -c SHA256SUMS)

mkdir -p "$comfy_root/comfy/ldm/minimax" "$comfy_root/comfy_extras"
install -m 0644 \
  "$overlay_root/comfy/ldm/minimax/model.py" \
  "$comfy_root/comfy/ldm/minimax/model.py"
install -m 0644 \
  "$overlay_root/comfy_extras/nodes_minimax_h3.py" \
  "$comfy_root/comfy_extras/nodes_minimax_h3.py"

model_path="$comfy_root/comfy/ldm/minimax/model.py"
if python3 - "$model_path" <<'PY'
from pathlib import Path
import sys
text = Path(sys.argv[1]).read_text()
raise SystemExit(0 if "tensor_split(2)" in text else 1)
PY
then
  (cd "$comfy_root" && patch -p1 < "$repo_root/patches/minimax_h3_disable_mlp_chunking.patch")
fi

python3 - "$model_path" <<'PY'
from pathlib import Path
import sys

text = Path(sys.argv[1]).read_text()
required = (
    "minimax_h3_video_row_mask",
    "minimax_h3_video_rows_t",
    "minimax_h3_audio_row_mask",
    "minimax_h3_audio_rows_t",
)
missing = [item for item in required if item not in text]
if missing:
    raise SystemExit(f"V5 H3 overlay is missing required row-mask seams: {missing}")
if "tensor_split(2)" in text:
    raise SystemExit("active tensor_split(2) MLP branch remains after installation")
if "return _mod_gate(x, gate_mlp, self.mlp(h), mod_segments)" not in text:
    raise SystemExit("full-sequence H3 MLP call was not found after installation")
print("V5 H3 runtime verified: row-mask seams present; MLP chunking disabled")
PY

sha256sum \
  "$comfy_root/comfy/ldm/minimax/model.py" \
  "$comfy_root/comfy_extras/nodes_minimax_h3.py"
