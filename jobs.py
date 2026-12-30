"""Run a list of controller jobs in parallel worker processes; finished jobs are skipped. usage: python jobs.py val|test NPROC FILE.json"""
import sys,os,json,subprocess,time
mode,n,f=sys.argv[1],int(sys.argv[2]),sys.argv[3]; J=json.load(open(f)); OUT=os.environ.get('MG_OUT','out'); t0=time.time()
J=[j for j in J if not os.path.exists(f"{OUT}/run_{mode}_{j.get('case','base')}_{j['name']}.json")]; run=[]; bad=0
print(len(J),'jobs to do',flush=True)
while J or run:
    while J and len(run)<n: j=J.pop(0); run.append((j['name'],subprocess.Popen([sys.executable,'experiments.py',mode,json.dumps([j])])))
    time.sleep(1)
    for r in run[:]:
        if r[1].poll() is not None: run.remove(r); bad+=r[1].returncode!=0
print('finished',round(time.time()-t0),'s, failed',bad,flush=True)
