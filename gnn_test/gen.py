"""Wrapper round the locked generator of ro3_confirm2, settings unchanged except the number of cohorts. Usage: python gen.py INPUTS OUT SEALED SEED COHORTS"""
import sys; sys.path.insert(0,'/root/ph/ro3_confirm2'); import generate_cohorts as g
i,o,s,seed,n=sys.argv[1:6]; g.COHORTS=int(n); sys.argv=['gen','--inputs',i,'--out',o,'--sealed',s,'--seed',seed]; g.main()
