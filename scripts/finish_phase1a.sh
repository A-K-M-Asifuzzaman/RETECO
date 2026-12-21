#!/usr/bin/env bash
# After the Kaggle rerank kernel. usage: finish_phase1a.sh train KERNEL_OUTPUT_DIR   -> fit + diagnose on TRAIN only
#                                        finish_phase1a.sh dev                       -> one dev evaluation; needs the train freeze committed
set -euo pipefail
cd "$(dirname "$0")/.."; P=.venv/bin/python; R=results/phase1a; FS=$R/first_stage; RR=$R/rerank; F=$R/final
all() { local f=0 p; for p in "$@"; do wait "$p" || f=1; done; [ $f = 0 ] || { echo "a parallel step FAILED"; exit 1; }; }
if [ "$1" = train ]; then
  $P -c "import json,sys; m=json.load(open('$2/run_meta.json')); assert not m['failed'], m['failed']; print('kernel', m['code_commit'][:7], m['gpus'], m['rerank_wall_s'], 's')"
  mkdir -p $RR $F $R/cmp_train $R/headroom; cp -R "$2/rerank/." $RR/; cp "$2/run_meta.json" $RR/
  $P - <<'PY'
import os, sys; sys.path.insert(0, 'src')
from reteco.evaluation import read_run
n = 0
for tr, subs in (('track1_tempo', ('1a', '1b')), ('track2_recor', ('2a',))):
    for dom in os.listdir(f'data/reteco_v1.1/{tr}'):
        for s in subs:
            for sp in ('train', 'dev'):
                top = lambda d, v: {t: set(x) for t, x in read_run(f'results/phase1a/{d}/{tr}/{dom}/run_{v}_{sp}.trec').items()}
                a, b = top('rerank', f'{s}_rr'), top('first_stage', f'{s}_fs'); assert a.keys() == b.keys(), (dom, s, sp)
                assert all(len(a[t]) == 100 and a[t] <= b[t] for t in a), (dom, s, sp); n += len(a)
print('reranked topics complete:', n)
PY
  pids=(); for s in 1a 1b 2a; do $P scripts/fuse_cv.py fit --sub $s --inputs $FS:${s}_fs $RR:${s}_rr --out $F --name ${s}_final > $F/$s.log & pids+=($!); done; all "${pids[@]}"; cat $F/*.log
  pids=(); for s in 1a 1b 2a; do
    $P scripts/test_oof.py $F/${s}_final.json $FS/${s}_fs.json $R/cmp_train/final_${s}_vs_fs.json & pids+=($!)
    $P scripts/constraint_headroom.py $F $s:${s}_final > $R/headroom/${s}_final.json & pids+=($!); done
  $P scripts/evaluate_runs.py --data data/reteco_v1.1 --runs $RR --split train --out $RR/eval_train.json > $RR/eval_train.txt & pids+=($!)
  $P scripts/evaluate_runs.py --data data/reteco_v1.1 --runs $F --split train --out $F/eval_train.json > $F/eval_train.txt & pids+=($!)
  $P scripts/diagnose_bottleneck.py $F 1a:1a_final 1b:1b_final 2a:2a_final > $R/bottleneck_final.json & pids+=($!)
  all "${pids[@]}"; grep -h nDCG@10 $RR/eval_train.txt $F/eval_train.txt
else
  git diff --quiet HEAD -- $F/1a_final.json $F/1b_final.json $F/2a_final.json $FS && git ls-files --error-unmatch $F/{1a,1b,2a}_final.json >/dev/null || { echo "commit the frozen configs first"; exit 1; }
  [ ! -e $F/eval_dev.json ] || { echo "dev was already evaluated once; refusing a second look"; exit 1; }
  pids=(); for s in 1a 1b 2a; do $P scripts/fuse_cv.py apply --config $F/${s}_final.json --split dev & pids+=($!); done; all "${pids[@]}"
  mkdir -p $R/cmp_dev; pids=(); D=data/reteco_v1.1
  for d in $FS $RR $F; do $P scripts/evaluate_runs.py --data $D --runs $d --split dev --out $d/eval_dev.json > $d/eval_dev.txt & pids+=($!); done
  for s in 1a 1b 2a; do o=$s; [ $s = 2a ] && o=2a_hist
    $P scripts/compare_runs.py --data $D --split dev --a $FS:${s}_fs --b $R/bm25_repro:$o > $R/cmp_dev/${s}_fs_vs_bm25.json & pids+=($!)
    $P scripts/compare_runs.py --data $D --split dev --a $F:${s}_final --b $R/bm25_repro:$o > $R/cmp_dev/${s}_final_vs_bm25.json & pids+=($!)
    $P scripts/compare_runs.py --data $D --split dev --a $F:${s}_final --b $FS:${s}_fs > $R/cmp_dev/${s}_final_vs_fs.json & pids+=($!); done
  all "${pids[@]}"; grep -h nDCG@10 $FS/eval_dev.txt $RR/eval_dev.txt $F/eval_dev.txt
  $P - <<'PY'
import glob, json, os, sys; sys.path.insert(0, 'src')
from reteco.stats import holm
d = {os.path.basename(f)[:-5]: json.load(open(f))['domain'] for f in sorted(glob.glob('results/phase1a/cmp_dev/[12]*.json'))}
h = holm({k: v['p_randomization'] for k, v in d.items()}); json.dump(h, open('results/phase1a/cmp_dev/holm.json', 'w'), indent=1)
for k, v in d.items(): print(f"{k:20s} {v['delta']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] p={v['p_randomization']:.4f} Holm reject={h[k]}")
PY
fi
