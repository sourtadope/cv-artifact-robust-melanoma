#!/usr/bin/env bash
# Clone the external repositories this project builds on, pinned to the commits that were checked.
# They are NOT copied into this repository: none of them has a licence file, so they are fetched
# from the authors' GitHub and cited (see README, "External resources").
set -euo pipefail
DEST="${1:-external}"
mkdir -p "$DEST"

fetch () {  # name url commit
  local name=$1 url=$2 commit=$3
  if [ ! -d "$DEST/$name/.git" ]; then
    git clone -q "$url" "$DEST/$name"
  fi
  git -C "$DEST/$name" fetch -q --depth 1 origin "$commit" 2>/dev/null || true
  git -C "$DEST/$name" checkout -q "$commit"
  echo "$name @ $(git -C "$DEST/$name" rev-parse --short HEAD)"
}

# Bissoto et al., ECCV-W 2022: trap sets (6 bias levels x 10 splits) + inferred artifact labels for ISIC 2019
fetch artifact-generalization-skin https://github.com/alceubissoto/artifact-generalization-skin.git 54b20fbcd53524616f64bb5b9237eebc2cb270b8
# Bissoto et al., CVPR-W 2020: manual artifact annotations (ISIC 2018, 2594 images; Atlas, 872 images)
fetch debiasing-skin https://github.com/alceubissoto/debiasing-skin.git f93c8654f50c581544f32ad6b1450cb925a176ff
# Yan et al., MICCAI 2023: EPVT code
fetch EPVT https://github.com/SiyuanYan1/EPVT.git 8d46593a091ad41c92508e1569a108953cacfb31
