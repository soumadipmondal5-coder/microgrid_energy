#!/bin/bash
# After the development-case tuning: run the scenario version of AH-MPC and S-MPC with LightGBM medians on the sites given as arguments
until [ -f ahs_dev.json ] && [ "$(python -c "import json;print(len(json.load(open('ahs_dev.json'))))")" = 4 ]; do sleep 3; done
python - <<'P'
import json,os
g=min(json.load(open('ahs_dev.json')),key=lambda r:r['total'])
c=dict(kind='mpc',S=10,capq=.5,crn=1,lam=.15,floor=0,cvar=0)
J=[dict(name='ahs',cfg=dict(c,mu=g['mu'],pwt=g['pwt'],fcs='cal')),dict(name='smpc_gbm',cfg=dict(c,mu=1.0,pw=.1,fcs='gbm'))]
t='jobs_ahs.json.%d'%os.getpid(); json.dump(J,open(t,'w')); os.replace(t,'jobs_ahs.json'); print(J)
P
for k in "$@"; do MG_CASE=nec MG_SITE=$k MG_CFG=$PWD/out MG_OUT=$PWD/out_s$k python jobs.py test 1 jobs_ahs.json; echo "site $k done"; done
