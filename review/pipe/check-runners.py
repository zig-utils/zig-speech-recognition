import subprocess as sp,json,time,datetime
def gh(*args):
 return sp.check_output(['gh',*args],timeout=35,text=True)
def api(path):
 return json.loads(gh('api',path))
def report(*args):
 print(datetime.datetime.now().isoformat(timespec='seconds'),*args,flush=True)
runs={'zig-audio':('52151272795','c4dc73516d4d71ce7024d9ceaebc5887f064fa5b'),'zig-speech-recognition':('52151961502','a7b8688b8d6cbd3109128d6f7b603ab8788908a9')}
last={}
retried={'161262528292','161264732925'}
while runs:
 for repo,(run,head) in list(runs.items()):
  prefix='repos/zig-utils/'+repo
  try:
   info=api(f'{prefix}/actions/runs/{run}')
   assert info['head_sha']==head
   jobs=api(f'{prefix}/actions/runs/{run}/jobs?filter=latest&per_page=100')['jobs']
   details=[(j['name'],j['id'],j['status'],j['conclusion'],[s['name'] for s in j['steps'] if s['status']=='in_progress']) for j in jobs if j['conclusion']!='success']
   state=(info['status'],info['conclusion'],len(jobs),details)
   if last.get(repo)!=state:
    report(repo,*state)
    last[repo]=state
   if info['status']!='completed':continue
   if info['conclusion']=='success':
    del runs[repo]
    continue
   pending=[j for j in jobs if j['conclusion']!='success']
   if len(pending)!=1:raise RuntimeError(details)
   job=pending[0]
   jobid=str(job['id'])
   if jobid in retried:continue
   annotations=api(f'{prefix}/check-runs/{jobid}/annotations')
   if job['name']=='Test (macos-latest)' and job['conclusion']=='cancelled' and not job['steps'] and not job['runner_name'] and any('job was not acquired by Runner of type hosted' in a['message'] for a in annotations):
    report(repo,'No hosted runner, requeuing same job',jobid)
    gh('run','rerun',run,'--job',jobid,'--repo','zig-utils/'+repo)
    retried.add(jobid)
   else:raise RuntimeError((details,annotations))
  except (sp.TimeoutExpired,sp.CalledProcessError) as e:report('gh error',str(e))
 if runs:time.sleep(60)
