"""Wrapper round the locked generator. Usage: python gen.py F|H|V INPUTS OUT SEALED SEED"""
import sys; sys.path.insert(0,'/mnt/project-files/thesis/ro3_confirm2')
import math,generate_cohorts as g
k,i,o,s,seed=sys.argv[1:6]; inc,var=g.incident,g.vary
if k!='F': g.COHORTS=4
def half(*a,**b):
    ev,*r=inc(*a,**b); return ([(d,p,w,{c:math.ceil(n/2) for c,n in e.items()}) for d,p,w,e in ev],*r)
if k=='H': g.incident=half
if k=='V': g.vary=lambda x,level,sd:var(x,3,sd)   # level 3 of vary.py = 50%
sys.argv=['gen','--inputs',i,'--out',o,'--sealed',s,'--seed',seed]; g.main()
