"""Finite parallel execution of an explicit episode plan.

This is a job runner, not part of the policy. It never sends scorer information
back to an actor, retries failed seeds, or edits a frozen candidate.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, obj):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    temporary.replace(path)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output-root',type=Path,required=True)
    parser.add_argument('--course-root',type=Path,required=True)
    parser.add_argument('--gpus',default='0,1,3,4')
    parser.add_argument('--graph',type=Path)
    parser.add_argument('--image-every',type=int,default=100)
    args=parser.parse_args(argv)
    plan=json.loads(args.plan.read_text())
    jobs=plan['episodes']
    if not jobs:
        raise ValueError('Episode plan is empty')
    output=args.output_root.resolve()
    output.mkdir(parents=True,exist_ok=False)
    revision=Path(__file__).resolve().parent.parent
    gpus=[str(int(x)) for x in args.gpus.split(',')]
    manifest=dict(started_utc=now(),status='running',finite_episode_count=len(jobs),
                  plan=plan,revision_directory=str(revision),gpus=gpus,
                  graph=None if args.graph is None else str(args.graph.resolve()),
                  runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  jobs=[dict(index=i,config=job,status='pending') for i,job in enumerate(jobs)])
    manifest_path=output/'campaign.json'
    write_json(manifest_path,manifest)
    work=queue.Queue()
    for index,job in enumerate(jobs):work.put((index,job))
    lock=threading.Lock()

    def update(index,**fields):
        with lock:
            manifest['jobs'][index].update(fields)
            write_json(manifest_path,manifest)

    def worker(gpu):
        while True:
            try:index,job=work.get_nowait()
            except queue.Empty:return
            name=f"{index:04d}_{job['task']}_{job.get('profile','basic')}_{job['seed']}"
            run=output/name
            command=[sys.executable,'-u','-m','native_nn.evaluate',
                     '--task',job['task'],'--profile',job.get('profile','basic'),
                     '--seed',str(job['seed']),'--output-dir',str(run),
                     '--course-root',str(args.course_root.resolve()),
                     '--image-every',str(job.get('image_every',args.image_every)),
                     '--label',str(plan.get('name','finite_matrix'))]
            if job.get('max_steps') is not None:
                command.extend(('--max-steps',str(job['max_steps'])))
            if job.get('private_diagnostics'):
                command.append('--private-diagnostics')
            env=os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=gpu,A3_NN_DEVICE='cuda',
                       OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MUJOCO_GL='egl',
                       PYTHONPATH=str(revision)+':'+str(args.course_root.resolve()/'src'))
            if args.graph:
                env['A3_NN_GRAPH']=str(args.graph.resolve())
            else:
                env.pop('A3_NN_GRAPH',None)
                env.pop('A3_NN_INITIAL_STATE',None)
            started=time.perf_counter()
            try:
                with (output/(name+'.log')).open('x') as log:
                    process=subprocess.Popen(command,cwd=revision,env=env,
                                             stdout=log,stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL)
                    update(index,status='running',started_utc=now(),pid=process.pid,
                           gpu=gpu,run_directory=str(run),command=command)
                    code=process.wait()
                fields=dict(exit_code=code,finished_utc=now(),wall_seconds=time.perf_counter()-started)
                summary_path=run/'summary.json'
                if summary_path.exists():
                    fields['summary']=json.loads(summary_path.read_text())
                    fields['status']=fields['summary'].get('status','completed')
                else:
                    fields.update(status='infrastructure_error',error='No final summary.json')
                raw=run/'episode_raw.json'
                if raw.exists():
                    d=json.loads(raw.read_text())
                    fields['official']={k:d.get(k) for k in ('success','score','max_score','steps','failure_reason')}
                update(index,**fields)
            except Exception as exc:
                update(index,status='infrastructure_error',error=f'{type(exc).__name__}: {exc}',finished_utc=now())
            finally:
                work.task_done()

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures=[pool.submit(worker,gpu) for gpu in gpus]
        for future in futures:future.result()
    completed=[job for job in manifest['jobs'] if job.get('official') is not None]
    summary=dict(planned=len(jobs),scored=len(completed),
                 successful=sum(bool(j['official']['success']) for j in completed),
                 score=sum(j['official']['score'] or 0 for j in completed),
                 max_score=sum(j['official']['max_score'] or 0 for j in completed),
                 unscored=len(jobs)-len(completed),
                 status='completed',finished_utc=now(),
                 scope=plan.get('scope','unspecified'),
                 note='Scored outcomes retain the official evaluator; unscored errors are not hidden or replaced.')
    manifest.update(status='completed',finished_utc=now(),summary=summary)
    write_json(manifest_path,manifest)
    write_json(output/'campaign_summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
