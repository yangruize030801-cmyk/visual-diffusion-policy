from pathlib import Path
import json,os,re,time,subprocess,sys
root=Path(__file__).resolve().parent
def read(p):
    try:return json.loads(p.read_text(encoding='utf-8-sig'))
    except (FileNotFoundError,json.JSONDecodeError):return None
r={'checked_unix':time.time(),'queue':read(root/'QUEUE_STATUS.json'),'batch_completed':read(root/'COMPLETED.json'),'keepawake':read(root/'keepawake.json'),'tasks':{}}
if r['queue']:
    pid=r['queue'].get('child_pid')
    try:
        cmd=Path('/proc',str(pid),'cmdline').read_bytes().replace(b'\x00',b' ').decode(errors='replace') if pid else ''
    except FileNotFoundError:cmd=''
    r['queue']['child_alive']=bool(cmd and str(root) in cmd)
    r['queue']['child_command']=cmd
for task in ['lift','transport']:
    d=root/task
    render=d/'logs/render_full.log'
    lines=render.read_text().splitlines() if render.exists() else []
    rendered=[int(m.group(1)) for line in lines if (m:=re.search(r'ep (\d+): wrote',line))]
    raw=d/'data/raw'
    r['tasks'][task]={'raw_bytes':sum(p.stat().st_size for p in raw.glob('*.hdf5*')),'rendered_demos':len(rendered),'conversion':read(d/'data/processed/CONVERSION_COMPLETE.json'),'dp':read(d/'runs/dp/STATUS.json'),'dsrl':read(d/'runs/dsrl/STATUS.json'),'completion':read(d/'COMPLETED.json'),'compatibility_gates':{name:(read(d/path) or {}).get('state','pending') for name,path in [('interface','preflight/interface_fixture/checks/preflight_report.json'),('dp_io_resume','preflight/dp_io/IO_RESUME_PASSED.json'),('paired_eval','preflight/eval_route/results/PAIRED_AUDIT.json')]}}
for task,d in r['tasks'].items():
    if d['conversion'] and '--full' not in sys.argv:
        d['conversion']={key:d['conversion'][key] for key in ['status','num_demos','train_demos','val_demos','state_dim','action_dim','object_state_excluded']}
    for phase in ['dp','dsrl']:
        progress=d[phase]
        if progress and 'updated_unix' in progress:
            progress['progress_age_seconds']=max(0,time.time()-progress['updated_unix'])
    report=read(root/task/'logs/render_smoke.done.json')
    d['render_smoke']=report
    d['evaluations']={}
    for mode in ['dp','dsrl']:
        report=read(root/task/'eval'/('visual_'+mode+'_result.json'))
        d['evaluations'][mode]={k:report[k] for k in ['state','num_episodes','successes','success_rate']} if report else read(root/task/'eval'/(mode+'_STATUS.json'))
r['video_queue']=read(root/'videos/STATUS.json')
r['videos_completed']=read(root/'videos/COMPLETED.json')
print(json.dumps(r,indent=2))
