#!/usr/bin/env bash
# PE-G S=3 train/val sets -> data/PE-G/*.parquet (kept if already there).
set -euo pipefail
cd "$(dirname "$0")"
if [[ -d "$PWD/env/bin" ]]; then export PATH="$PWD/env/bin:$PATH"; fi
PY="${PYTHON_BIN:-$(command -v python || command -v python3)}"

mkdir -p data/PE-G
"$PY" - <<'PY'
import pathlib
from huggingface_hub import hf_hub_download

out = pathlib.Path("data/PE-G")
out.mkdir(parents=True, exist_ok=True)
for rel in ("PE-G/train_dtg_S3.parquet", "PE-G/val_dtg_S3.parquet"):
    dst = out / pathlib.Path(rel).name
    if dst.exists() and dst.stat().st_size > 0:
        print(f"keep {dst} ({dst.stat().st_size} B)")
        continue
    dl = hf_hub_download(repo_id="WorkingOut/T3_data", repo_type="dataset", filename=rel)
    dst.write_bytes(pathlib.Path(dl).read_bytes())
    print(f"saved {dst} ({dst.stat().st_size} B)")
PY
ls -lh data/PE-G
