#!/bin/bash
# Phase 4 ablations on one GPU pod: on-pod downloads -> prep_v2 -> siblings -> contract tests ->
# A1 base -> A2 +peak -> A3 +koleo (20k steps each, identical seed/data order, cosine LR, eval every 2.5k, best-V2 ckpt)
# -> embedding_diag on each best ckpt -> upload to the private Kaggle dataset meherdeepak2005/casmi26-v2-ablations
# after every ablation. A1 stops at step 50 if median sec/step > FAIL_SEC.
set -uxo pipefail
W=${W:-/workspace/w}; mkdir -p $W/data/ext $W/v2 $W/assets $W/old $W/abl; cd $W
WORKERS=${WORKERS:-$(nproc)}
STEPS=${STEPS:-20000}
FAIL_SEC=${FAIL_SEC:-0.25}
[ -d repo ] || git clone -q https://github.com/MeherDeepak-2005/casmi26-newstack.git repo
cd repo && git pull -q --ff-only && cd $W
pip install -q 'kaggle>=2.0.0' rdkit==2026.3.3 pyarrow || exit 1
mark() { echo "STAGE $1 $(date +%T)"; }
mark data
# sequential: 4 concurrent kaggle CLI starts crashed on import (first run writes its config)
( cd data && [ -f train.parquet ] || { kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -f train.parquet -p . -q && unzip -o -q train.parquet.zip && rm -f train.parquet.zip; } )
( cd data/ext && [ -f ext_spectra.parquet ] && [ -f splits.json ] || kaggle datasets download meherdeepak2005/casmi26-ext-phase123 -p . --unzip -q -o )
( cd assets && [ -f library.npz ] || kaggle datasets download meherdeepak2005/casmi26-newstack-assets -f library.npz -p . -q )
( cd old && [ -f spec2mol_r.pt ] || kaggle datasets download meherdeepak2005/casmi26-spec2mol-r-old -p . --unzip -q )
for f in data/train.parquet data/ext/ext_spectra.parquet data/ext/splits.json assets/library.npz old/spec2mol_r.pt; do
  [ -s $f ] || { echo "MISSING $f"; mark ABORT; exit 1; }
done
( cd assets && [ -f library.npz ] || { unzip -o -q library.npz.zip && rm -f library.npz.zip; } )
ls -la data data/ext assets old
cd repo
mark tests;    python newstack/test_graph_contract.py 2>&1 | tail -4
mark prep;     [ -f $W/v2/prepared_v2.pt ] || python -u newstack/prep_v2.py --train $W/data/train.parquet --ext $W/data/ext --out $W/v2 --workers $WORKERS || exit 1
mark siblings; [ -f $W/v2/siblings_v2.pt ] || python -u newstack/build_siblings.py --prepared $W/v2/prepared_v2.pt --out $W/v2/siblings_v2.pt --n-train ${NTRAIN:-12000} --n-v3 1500 --workers $WORKERS || exit 1
O=$W/abl_up; mkdir -p $O
cp $W/v2/prep_report.json $O/
python - <<PY
import torch,json; r=torch.load('$W/v2/siblings_v2.pt',weights_only=False)['report']; json.dump(r,open('$O/siblings_report.json','w'),indent=1)
PY
cat > $O/dataset-metadata.json <<JS
{"title": "casmi26-v2-ablations", "id": "meherdeepak2005/casmi26-v2-ablations", "licenses": [{"name": "CC0-1.0"}]}
JS
CREATED=0
upload() {
  if [ $CREATED = 0 ]; then kaggle datasets create -p $O -q && CREATED=1 || { kaggle datasets version -p $O -m "$1" -q; CREATED=1; }
  else kaggle datasets version -p $O -m "$1" -q; fi
}
run_abl() {   # name terms extra-args...
  local N=$1 T=$2; shift 2
  local R=$W/abl/$N; mkdir -p $R
  mark "train_$N"
  python -u newstack/train_v2.py --prepared $W/v2/prepared_v2.pt --siblings $W/v2/siblings_v2.pt --out $R \
    --steps $STEPS --batch 64 --list 32 --warmup 500 --tau-freeze 500 --sched cosine --eval-every 2500 --eval-n 5000 \
    --grad-step 100 --terms $T --w-peak 0.6 "$@" 2>&1 | tee $R/train.log
  local rc=${PIPESTATUS[0]}
  cp $R/train.log $O/${N}_train.log
  [ -f $R/failfast.json ] && cp $R/failfast.json $O/${N}_failfast.json
  if [ $rc != 0 ]; then
    mark "FAILED_$N rc=$rc"; upload "$N failed rc=$rc"; mark ABORT; exit $rc
  fi
  for f in evals.json smoke_summary.json history.json; do cp $R/$f $O/${N}_$f; done
  cp $R/hybrid_v2_best.pt $O/${N}_best.pt
  mark "diag_$N"
  ( cd analysis && python -u embedding_diag.py --train $W/data/train.parquet --library $W/assets/library.npz \
      --old-dir $W/old --v2 $N=$R/hybrid_v2_best.pt --rules ../newstack/analog_gen.py --limit 60 --sample 4000 \
      --threads $WORKERS --out $R/embedding_diag.json ) > $R/diag.log 2>&1 || mark "DIAG_FAILED_$N"
  cp $R/diag.log $O/${N}_diag.log; [ -f $R/embedding_diag.json ] && cp $R/embedding_diag.json $O/${N}_embedding_diag.json
  mark "upload_$N"; upload "$N done $(git rev-parse --short HEAD)"
  mark "done_$N"
}
run_abl A1_base base --fail-step 50 --fail-sec $FAIL_SEC
run_abl A2_peak base,peak
run_abl A3_koleo base,peak,koleo
mark ALLDONE
