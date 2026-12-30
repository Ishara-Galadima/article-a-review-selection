#!/bin/bash
# generate, score, select, lock, then open the list once
export G=/mnt/project-files/thesis/multi_scenario/missing_type_test K=/root/mt W=/root/mt/w PYTHONPATH=/root/pd2:/root/ph/stub OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore
log(){ echo "$(date -u +'%F %H:%M') UTC: $1" >> $G/RUN_LOG.txt; }
if [ ! -d $K/sealed ]; then python3 -c "import secrets,subprocess,sys; sys.exit(subprocess.run([sys.executable,'$G/gen.py','$K/in','$K/out','$K/sealed',str(secrets.randbits(60))],stdout=open('$G/CODES.txt','w')).returncode)" || exit 1; log "cohorts and list created, list not opened"; fi
score(){ [ -f $W/s$1.npz ] || (cd /root/ph/ro3_confirm2 && python3 run_test.py score $K/out/cohort$1_edges.csv.gz $W/t$1.npz $K/out/cohort$1_confirmed_incidents.csv && mv $W/t$1.npz $W/s$1.npz) > $W/log_s$1.txt 2>&1; }
pub(){ [ -f $W/p$1.npz ] || (python3 $G/../../ro2_published/published.py $K/out/cohort$1_edges.csv.gz $W/q$1.npz && mv $W/q$1.npz $W/p$1.npz) > $W/log_p$1.txt 2>&1; }
sel(){ until [ -f $W/s$1.npz ] && [ -f $W/p$1.npz ]; do sleep 5; done; [ -f $W/c$1.npz ] || (python3 $G/choose.py $W/s$1.npz $W/p$1.npz $K/out/cohort$1_confirmed_incidents.csv $K/out/cohort$1_confirmed_types.csv $W/d$1.npz && mv $W/d$1.npz $W/c$1.npz) > $W/log_c$1.txt 2>&1; }
export -f score pub sel
seq 8 | xargs -P 1 -I{} bash -c 'pub {}' & seq 8 | xargs -P 3 -I{} bash -c 'score {}' & wait; log "all cohorts scored"
seq 8 | xargs -P 4 -I{} bash -c 'sel {}'
ls $W/c[1-8].npz | wc -l | grep -qx 8 || { log "stopped: selections missing"; exit 1; }
(cd $W; sha256sum c?.npz) > $G/SELECTIONS_LOCK.txt; log "selections locked"
python3 $G/evaluate.py $W $K/sealed $G/results > $G/RESULT.txt 2>&1; cp -r $K/sealed $G/; log "list opened, evaluated once"; touch $W/DONE
