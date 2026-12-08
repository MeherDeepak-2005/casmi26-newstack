#!/bin/bash
# Paired ICE/GL replay arms on one proxy panel; scores each arm with the competition-pinned RDKit.
#   bash run_arms.sh np250
set -x
export PYTHONPATH=/kaggle/rdkit2026   # notebook installs rdkit 2026.03.3 from a wheel; the image has none
P=$1; R=/kaggle/repo; C=/kaggle/proxy/$P/proxy_capture; O=/kaggle/arms/$P; mkdir -p $O
rm -rf /kaggle/input/panel; mkdir -p /kaggle/input/panel; cp $R/analysis/proxy/out/$P/test.parquet /kaggle/input/panel/
AN=$R/runs/proxy_$P/analog_cands.json; OURS=$R/newstack/out/analogs_$P.json
cd $R/newstack/replay
python icegl_replay.py --pre $C/submission_pre_icegl2.csv --out $O/base.csv --tag base > $O/base.log 2>&1
for spec in "a2n1:2:1:0.8" "a2n3:2:3:0.8" "a6n3:6:3:0.8" "a11n5:11:5:0.8" "a6n3all:6:3:1.01"; do
  IFS=: read t at n tau <<< "$spec"
  python icegl_replay.py --pre $C/submission_pre_icegl2.csv --out $O/$t.csv --tag $t --ours $OURS --analog $AN \
     --n $n --tau $tau --at $at --analog-out $O/analog_$t.json > $O/$t.log 2>&1 &
done
wait
cd $R
for f in $O/*.csv; do t=$(basename $f .csv); a=$AN; [ -f $O/analog_$t.json ] && a=$O/analog_$t.json
  PYTHONPATH=/kaggle/rdkit2026 python analysis/proxy/score_proxy.py --panel $P --sub $C/submission_pre_icegl2.csv --vs $f --analog $a --json $O/score_$t.json > /dev/null 2>&1
  python -c "import json;d=json.load(open('$O/score_$t.json'));b=d['paired_B_minus_A'];print('$P $t', 'B', round(d.get('B',{}).get('mrr',float('nan')) if isinstance(d.get('B'),dict) else float('nan'),4), 'dMRR vs pre-ICEGL', round(b['delta_mrr'],4), '+%d/-%d'%(b['top1_rescues'],b['top1_breaks']), {k:round(v,3) for k,v in b['by_class'].items()})"
done
echo ARMS_DONE $P
