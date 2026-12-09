#!/bin/bash
# Phase 4 smoke on a GPU pod: on-pod downloads -> prep_v2 -> siblings -> contract tests -> 200-step HybridV2-M smoke
# -> upload outputs to the private Kaggle dataset meherdeepak2005/casmi26-v2-smoke.
set -euxo pipefail
W=${W:-/workspace/w}; mkdir -p $W/data/ext $W/v2; cd $W
WORKERS=${WORKERS:-14}
[ -d repo ] || git clone -q https://github.com/MeherDeepak-2005/casmi26-newstack.git repo
cd repo && git pull -q --ff-only && cd $W
pip install -q 'kaggle>=2.0.0' rdkit==2026.3.3 pyarrow
mkdir -p ~/.config/kaggle
mark() { echo "STAGE $1 $(date +%T)"; }
mark data
( cd data && [ -f train.parquet ] || { kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -f train.parquet -p . -q && unzip -o -q train.parquet.zip && rm -f train.parquet.zip; } ) &
( cd data/ext && [ -f ext_spectra.parquet ] || kaggle datasets download meherdeepak2005/casmi26-ext-phase123 -p . --unzip -q ) &
wait
cd repo
mark tests;    python newstack/test_graph_contract.py 2>&1 | tail -4
mark prep;     [ -f $W/v2/prepared_v2.pt ] || python -u newstack/prep_v2.py --train $W/data/train.parquet --ext $W/data/ext --out $W/v2 --workers $WORKERS
mark siblings; [ -f $W/v2/siblings_v2.pt ] || python -u newstack/build_siblings.py --prepared $W/v2/prepared_v2.pt --out $W/v2/siblings_v2.pt --n-train ${NTRAIN:-12000} --n-v3 1500 --workers $WORKERS
mark smoke;    python -u newstack/train_v2.py --prepared $W/v2/prepared_v2.pt --siblings $W/v2/siblings_v2.pt --out $W/v2/smoke --steps 200 --smoke --batch 64 --list 32 --eval-n 600
mark upload
O=$W/upload; mkdir -p $O
cp $W/v2/smoke/* $W/v2/prep_report.json $O/
python - <<EOF
import torch,json; r=torch.load('$W/v2/siblings_v2.pt',weights_only=False)['report']; json.dump(r,open('$O/siblings_report.json','w'),indent=1)
EOF
cat > $O/dataset-metadata.json <<EOF
{"title": "casmi26-v2-smoke", "id": "meherdeepak2005/casmi26-v2-smoke", "licenses": [{"name": "CC0-1.0"}]}
EOF
kaggle datasets create -p $O -q || kaggle datasets version -p $O -m "smoke $(git rev-parse --short HEAD)" -q
mark done
