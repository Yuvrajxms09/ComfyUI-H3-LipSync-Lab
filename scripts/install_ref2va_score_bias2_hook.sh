#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 /path/to/ComfyUI" >&2
  exit 2
fi

comfy_root="$(cd "$1" && pwd -P)"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
lab_root="$comfy_root/custom_nodes/ComfyUI-H3-LipSync-Lab"
nodes_path="$lab_root/nodes.py"
score_bias_path="$lab_root/score_bias.py"
score_bias_source="$repo_root/score_bias.py"

if [[ ! -f "$nodes_path" ]]; then
  echo "missing LipSync Lab custom node checkout: $lab_root" >&2
  echo "clone this repository under ComfyUI/custom_nodes/ComfyUI-H3-LipSync-Lab first" >&2
  exit 1
fi

if [[ ! -f "$score_bias_source" ]]; then
  echo "missing committed Score Bias implementation: $score_bias_source" >&2
  exit 1
fi

if ! grep -Fq 'from . import score_bias' "$nodes_path" || \
   ! grep -Fq 'score_bias.apply(full, q, k, v, base, transformer_options)' "$nodes_path"; then
  echo "this LipSync Lab checkout does not contain the committed Score Bias hook" >&2
  echo "update the Lab repository instead of applying a runtime patch" >&2
  exit 1
fi

install -m 0644 "$score_bias_source" "$score_bias_path"

python3 - "$nodes_path" "$score_bias_path" <<'PY'
from pathlib import Path
import sys

nodes = Path(sys.argv[1]).read_text()
score_bias = Path(sys.argv[2]).read_text()
required_nodes = (
    "from . import score_bias",
    "score_bias.apply(full, q, k, v, base, transformer_options)",
)
missing = [item for item in required_nodes if item not in nodes]
if missing:
    raise SystemExit(f"Score Bias hook is incomplete in nodes.py: {missing}")
if "BIAS = 2.0" not in score_bias or "TIME_SCALE = 8.0" not in score_bias:
    raise SystemExit("installed score_bias.py is not the fixed Bias 2.0/8.0 implementation")
print("Score Bias 2 hook verified: nodes.py imports and applies score_bias.py")
PY

echo "Launch the selected lane with H3_SCORE_BIAS_ACTIVE=1."
echo "Use H3_SCORE_BIAS_ACTIVE=0 or unset it only for the 25-step regression control."
