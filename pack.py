"""Collect code and stored results into two archives. usage: python pack.py DEST"""
import os,sys,glob,zipfile,io,numpy as np
D=sys.argv[1]; os.makedirs(D,exist_ok=True)
CODE='README.md data.py forecast.py models.py hybrid.py ems.py simulate.py experiments.py jobs.py mkjobs.py settings.json offline.py dev2.py smpc_dev.py ahs_dev.py ahs_queue.sh netcheck.py sites.py sitefc.py sitefc.sh sitefc_table.py analyze.py tables.py facts.py fig1.py figs.py draw1.py draw2.py mksites.py pso.c vf.c vf.py pack.py'.split()
miss=[f for f in CODE if not os.path.exists(f)]; print('missing',miss)
CODE=[f for f in CODE if f not in miss]+sorted(glob.glob('jobs_*.json')+glob.glob('r[0-9]*.json')+['smpc_dev.json','ahs_dev.json'])
PAP=[f for f in glob.glob('paper/*.py')+glob.glob('paper/0*.md')+['paper/algs.json','paper/text.json','refs_raw.json','refs_arxiv.json'] if '_v' not in f and 'drafts' not in f and 'mktext' not in f]
with zipfile.ZipFile(f'{D}/code.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in CODE+PAP: z.write(f,'ah-mpc/'+f)
with zipfile.ZipFile(f'{D}/results.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(glob.glob('out/tables/*')+glob.glob('out/first_test/*')+glob.glob('out/*.json')+glob.glob('figures/*.png')): z.write(f,'results/'+f.replace('out/','case_A/',1))
    for k in range(6):
        for f in sorted(glob.glob(f'out_s{k}/run_test_*')+glob.glob(f'out_s{k}/ts_test_*')+glob.glob(f'out_s{k}/net_test_*')+glob.glob(f'out_s{k}/tables/*')): z.write(f,f'results/case_B/site_{k+1}/'+os.path.basename(f))
    for k,n in [('out','case_A')]+[(f'out_s{k}',f'case_B/site_{k+1}') for k in range(6)]:
        b=io.BytesIO(); np.savez_compressed(b,cal=np.load(f'{k}/fc_hybrid.npz')['cal'].astype('float16')); z.writestr(f'results/{n}/forecast_hybrid_calibrated.npz',b.getvalue())
print({f:round(os.path.getsize(f'{D}/{f}')/1e6,1) for f in('code.zip','results.zip')})
