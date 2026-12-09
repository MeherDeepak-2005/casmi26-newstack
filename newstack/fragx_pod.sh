#!/bin/bash
# FragX on a RunPod GPU: download library from Kaggle, enumerate fragments, train, score split B once, upload to Kaggle.
#   curl -sL https://raw.githubusercontent.com/MeherDeepak-2005/casmi26-newstack/main/newstack/fragx_pod.sh | bash
set -uxo pipefail
W=/workspace/fx; mkdir -p $W; cd $W
WORKERS=${WORKERS:-14}; STEPS=${STEPS:-20000}
mark() { echo "STAGE $1 $(date +%T)"; }
mark setup
pip install -q kaggle rdkit==2026.3.3 pyarrow pandas
mkdir -p ~/.config/kaggle
[ -d repo ] || git clone -q https://github.com/MeherDeepak-2005/casmi26-newstack.git repo
cd repo && git pull -q --ff-only; cd $W
mark download
[ -f assets/library.npz ] || kaggle datasets download meherdeepak2005/casmi26-newstack-assets -f library.npz -p assets --unzip -q
ls -la assets
mark fragments
[ -f fragx_frags.npz ] || python repo/newstack/fragx_build.py --lib assets/library.npz --out fragx_frags.npz --workers $WORKERS
UP=$W/up; mkdir -p $UP
up() {
  cp -f out/fragx_best.pt out/evals.json out/history.json out/final_B.json out/pairs_*_scores.parquet train.log $UP/ 2>/dev/null
  cat > $UP/dataset-metadata.json <<EOM
{"title": "casmi26-fragx", "id": "meherdeepak2005/casmi26-fragx", "licenses": [{"name": "CC0-1.0"}]}
EOM
  kaggle datasets status meherdeepak2005/casmi26-fragx >/dev/null 2>&1 && kaggle datasets version -p $UP -m "fragx $1" -q || kaggle datasets create -p $UP -q
}
mark train
python repo/newstack/fragx_train.py --lib assets/library.npz --frags fragx_frags.npz --out out --steps $STEPS \
    --batch 64 --K 8 --eval-every 2500 --final-b 2>&1 | grep --line-buffered -v Warning | tee train.log
rc=${PIPESTATUS[0]}
mark upload
up "rc$rc"
[ $rc -eq 0 ] && mark ALLDONE || mark FAILED
