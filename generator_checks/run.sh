#!/bin/bash
set -e
export G=/mnt/project-files/thesis/article_A/generator_checks K=/root/gc/keep W=/root/gc/w PYTHONPATH=/root/pd2:/root/ph/stub OMP_NUM_THREADS=1
mkdir -p $K $W; I=/mnt/user-data/uploads/PhD-Thesis/RO3_STAGE2_2026-12-24/inputs; mkdir -p $K/in; cp $I/r62_edges.csv.gz $I/r62_incident_actors.txt $K/in; cp /mnt/project-files/thesis/ro12_test/used_in_earlier_tests.txt $K/in
gen(){ [ -d $K/sealed_root/$1 ] && return; mkdir -p $K/sealed_root; python3 -c "import secrets,subprocess,sys; sys.exit(subprocess.run([sys.executable,'$G/gen.py','$1','$K/in','$K/out$1','$K/sealed_root/$1',str(secrets.randbits(60))],stdout=open('$G/CODES_$1.txt','w')).returncode)"; }
export -f gen; printf '%s\n' F H V | xargs -P 3 -I{} bash -c 'gen {}'
echo "$(date -u +'%F %H:%M') UTC: lists created, not opened" >> $G/RUN_LOG.txt
job(){ D=${1:0:1}; c=${1:1}; [ -f $W/$1.npz ] || (cd /root/ph/ro3_confirm2 && python3 run_test.py score $K/out$D/cohort${c}_edges.csv.gz $W/t$1.npz $K/out$D/cohort${c}_confirmed_incidents.csv && mv $W/t$1.npz $W/$1.npz); }
export -f job; printf '%s\n' F1 F2 F3 F4 F5 F6 F7 F8 H1 V1 H2 V2 H3 V3 H4 V4 | xargs -P 3 -I{} bash -c 'job {} > $W/log_{}.txt 2>&1'
(cd $W; sha256sum [FHV]?.npz) > $G/SCORES_LOCK.txt; echo "$(date -u +'%F %H:%M') UTC: scores locked" >> $G/RUN_LOG.txt
python3 $G/evaluate.py $W $K/sealed_root $G/results > $G/RESULT.txt 2>&1; cp -r $K/sealed_root $G/; echo "$(date -u +'%F %H:%M') UTC: lists opened, evaluated once" >> $G/RUN_LOG.txt; touch $W/DONE
