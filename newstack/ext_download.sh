#!/bin/bash
# Phase 1/2 raw downloads, run on the pod (never from the Mac). Resumable (wget -c); each source logs to $R/logs.
#   W=/root/w bash newstack/ext_download.sh [labeled|unlabeled|all]
set -uo pipefail
W=${W:-/root/w}; R=$W/data/ext/raw; mkdir -p $R/logs $R/msp $R/gems $W/data/lotus
Z=https://zenodo.org/api/records
get() { wget -c -q --tries=20 --retry-connrefused -O "$1" "$2" && echo "OK $1" || echo "FAIL $1"; }
labeled() {
  ( cd $W/data && [ -f train.parquet ] || { kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p . -q && unzip -o -q '*.zip' && rm -f *.zip; } ) > $R/logs/train.log 2>&1 &
  get $W/data/lotus/260413_frozen_metadata.csv.gz https://zenodo.org/records/19360665/files/260413_frozen_metadata.csv.gz > $R/logs/lotus.log 2>&1 &
  get $R/msnlib_ms2.parquet $Z/23492315/files/msnlib_ms2.parquet/content > $R/logs/msnlib.log 2>&1 &
  get $R/MultiMS2-0.0.1.zip $Z/17417089/files/zamboni-lab/MultiMS2-0.0.1.zip/content > $R/logs/multims2.log 2>&1 &
  ( for f in MSMS-Pos-bmdms-np_20200811.msp MSMS-Pos-Vaniya-Fiehn_Natural_Products_Library_20200109.msp \
             MSMS-Neg-Vaniya-Fiehn_Natural_Products_Library_20200109.msp MSMS-Pos-PlaSMA.msp MSMS-Neg-PlaSMA.msp \
             BioMSMS-Pos-PlaSMA.msp BioMSMS-Neg-PlaSMA.msp; do get $R/msp/$f $Z/10951913/files/$f/content; done ) > $R/logs/msp.log 2>&1 &
  get $R/gnps_library.json https://external.gnps2.org/gnpslibraryjson > $R/logs/gnps.log 2>&1 &
  get $R/tims_bench.zip $Z/20816379/files/data_clean_2026-06-23.zip/content > $R/logs/tims.log 2>&1 &
}
unlabeled() {
  ( for f in README.txt manifest.csv SHA256SUMS conversion_report.csv; do get $R/gems/$f $Z/20001888/files/$f/content; done
    for i in $(seq -f %05g 0 30); do f=GeMS_A10.mgf.part-$i.mgf.zst
      grep -q "$f" $R/gems/manifest.csv 2>/dev/null || grep -q "$f" $R/gems/SHA256SUMS 2>/dev/null || continue
      get $R/gems/$f $Z/20001888/files/$f/content; done ) > $R/logs/gems.log 2>&1 &
}
case "${1:-all}" in labeled) labeled;; unlabeled) unlabeled;; *) labeled; unlabeled;; esac
wait; echo DOWNLOADS_DONE; du -sh $R/* $W/data/train.parquet 2>/dev/null
