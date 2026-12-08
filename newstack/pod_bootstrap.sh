#!/bin/bash
# Full pod rebuild: data download -> library/LOTUS/popularity -> masked trainset -> reranker -> Kaggle assets dataset
# -> end-to-end smoke of ns_infer on the np250 proxy panel. Everything is downloaded on the pod itself.
#   curl -sL https://raw.githubusercontent.com/MeherDeepak-2005/casmi26-newstack/main/newstack/pod_bootstrap.sh | bash
set -euxo pipefail
W=${W:-/root/w}; mkdir -p $W/data/pubchem_prior $W/data/lotus; cd $W
[ -d repo ] || git clone -q https://github.com/MeherDeepak-2005/casmi26-newstack.git repo
cd repo && git pull -q --ff-only && ln -sfn $W/data data && cd $W
python -m venv --system-site-packages venv
PY=$W/venv/bin/python; K=$W/venv/bin/kaggle
venv/bin/pip install -q kaggle rdkit==2026.3.3 pyarrow pandas scikit-learn lightgbm
mkdir -p ~/.config/kaggle   # parallel kaggle calls race to create it
WORKERS=${WORKERS:-30}   # nproc reports the host (256), not the pod quota
mark() { echo "STAGE $1 $(date +%T)"; }
mark data
( cd data && [ -f train.parquet ] || { $K competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p . -q && unzip -o -q '*.zip' && rm -f *.zip; } ) &
( [ -f data/lotus/260413_frozen_metadata.csv.gz ] || wget -q -O data/lotus/260413_frozen_metadata.csv.gz https://zenodo.org/records/19360665/files/260413_frozen_metadata.csv.gz ) &
( cd data/pubchem_prior && for f in pc_ik14.npy pc_lsid.npy pc_lpmid.npy pc_n_depositors.npy pc_np.npy; do
    [ -f $f ] || { $K datasets download dmitriigluzdov/casmi26-pubchem-popularity-prior -f $f -p . -q; [ -f $f.zip ] && unzip -o -q $f.zip && rm $f.zip; }; done ) &
wait
cd repo
mark library;    [ -f newstack/out/library.npz ] || $PY newstack/build_library.py
mark lotus;      [ -f newstack/out/lotus.json ] || $PY newstack/lotus_table.py
mark popularity; [ -f newstack/out/pubchem_pop.json ] || $PY newstack/build_trainset.py popularity
mark trainset;   [ -f newstack/out/rerank_train.parquet ] || $PY newstack/build_trainset.py build --n 6000 --workers ${WORKERS:-30}
mark rerank;     $PY newstack/train_rerank.py --no-panel
mark assets
A=$W/assets; mkdir -p $A
cp newstack/out/library.npz newstack/out/lotus.json newstack/out/rerank_lgb.txt newstack/out/rerank_cols.json \
   newstack/chem.py newstack/site_eval.py newstack/ns_infer.py newstack/train_rerank.py $A/
cat > $A/dataset-metadata.json <<EOF
{"title": "casmi26-newstack-assets", "id": "meherdeepak2005/casmi26-newstack-assets", "licenses": [{"name": "CC0-1.0"}]}
EOF
if $K datasets status meherdeepak2005/casmi26-newstack-assets >/dev/null 2>&1; then
  $K datasets version -p $A -m "newstack $(git rev-parse --short HEAD)" -q
else
  $K datasets create -p $A -q
fi
mark smoke
cp analysis/proxy/out/np250/test.parquet /tmp/np_test.parquet
cp runs/proxy_np250/submission.csv /tmp/np_sub.csv
cp runs/proxy_np250/submission.csv /tmp/np_sub_base.csv
( cd newstack && NS_LIB=$PWD/out/library.npz $PY ns_infer.py /tmp/np_test.parquet /tmp/np_sub.csv ../runs/proxy_np250/analog_cands.json \
    --rerank out/rerank_lgb.txt --pc $W/data/pubchem_prior --lotus out/lotus.json --tau 1.5 --lam 1.0 --mode tail \
    --workers ${WORKERS:-30} --budget 900 )
$PY -c "import pandas as p;a=p.read_csv('/tmp/np_sub_base.csv');b=p.read_csv('/tmp/np_sub.csv');print('rows',len(a),len(b),'rank1 changed',(a.smiles.str.split(';').str[0]!=b.smiles.str.split(';').str[0]).sum(),'lists changed',(a.smiles!=b.smiles).sum())"
mark done
