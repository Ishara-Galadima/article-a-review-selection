#!/bin/bash
export G=/mnt/project-files/thesis/article_A/gnn_test K=/root/gn W=/root/gn/w PYTHONPATH=/root/pd2:/root/ph/stub OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore
log(){ echo "$(date -u +'%F %H:%M') UTC: $1" >> $G/RUN_LOG.txt; }
if [ ! -d $K/sealed ]; then python3 -c "import secrets,sys,runpy; sys.argv=['$G/gen.py','$K/in','$K/out','$K/sealed',str(secrets.randbits(60)),'4']; runpy.run_path('$G/gen.py')" > $G/CODES.txt || exit 1; log "cohorts and list created, list not opened"; fi
sc(){ [ -f $W/$1$2.npz ] || (python3 $G/$3 $K/out/cohort$2_edges.csv.gz $K/out/cohort$2_confirmed_incidents.csv $W/t$1$2.npz && mv $W/t$1$2.npz $W/$1$2.npz) > $W/log_$1$2.txt 2>&1; }
export -f sc
seq 4 | xargs -P 4 -I{} bash -c 'sc n {} nognn.py'
seq 4 | xargs -P 4 -I{} bash -c 'sleep $(( ({}-1)*60 )); sc s {} full.py'
ls $W/[ns][1-4].npz | wc -l | grep -qx 8 || { log "stopped: scores missing"; exit 1; }; log "all cohorts scored"
for c in 1 2 3 4; do python3 $G/choose.py $W/s$c.npz $W/n$c.npz $W/c$c.npz || exit 1; done
(cd $W; sha256sum c?.npz) > $G/SELECTIONS_LOCK.txt; log "selections locked"
python3 $G/evaluate.py $W $K/sealed $G/results > $G/RESULT.txt 2>&1; cp -r $K/sealed $G/; log "list opened, evaluated once"; touch $W/DONE
