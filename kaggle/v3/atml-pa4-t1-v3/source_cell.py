import gzip, json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

T0 = time.time()
COMMIT = "3adc0af5a480abaae0dfab2dc5c85c059170489c"                 # exact task1 commit; preflight and full run use the same code
SMOKE = False                     # True = preflight at tiny scale with the real model
BUDGET_SECONDS = 11 * 3600           # Kaggle hard limit is 12 h; leave time to save outputs
WORK = Path('/kaggle/working')
OUT_NAME = 'task1_smoke_results' if SMOKE else 'task1_results'

run_log = WORK / 't1_run.log'
class Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, data):
        for s in self.streams: s.write(data); s.flush()
    def flush(self):
        for s in self.streams: s.flush()
_log_fh = run_log.open('a', encoding='utf-8')
sys.stdout = Tee(sys.__stdout__, _log_fh)
sys.stderr = Tee(sys.__stderr__, _log_fh)

status = 'FAILED'
repo = WORK / 'ATML-PA4'
data = WORK / 'pa4-data'
out = WORK / OUT_NAME
try:
    root = Path('/kaggle/input')
    print('mode', 'SMOKE' if SMOKE else 'FULL', 'commit', COMMIT, flush=True)
    print('inputs', sorted(str(p) for p in root.rglob('*') if p.is_dir() and len(p.relative_to(root).parts) <= 3), flush=True)
    subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'])
    subprocess.run(['free', '-g'])
    subprocess.run(['df', '-h', '/kaggle/working'])

    # ---- course public data (unzipped Kaggle dataset -> gz layout the code expects)
    locked = next(p for p in root.rglob('c4_calibration_locked.jsonl*') if 'atml-pa4-public' in str(p))
    source = locked.parents[2]
    shutil.rmtree(data, ignore_errors=True)
    gzip_dirs = {'public_locked', 'kv_retrieval', 'mqar'}
    for path in source.rglob('*'):
        if not path.is_file():
            continue
        rel = path.relative_to(source)
        if path.suffix == '.jsonl' and path.parent.name in gzip_dirs:
            target = data / rel.with_suffix('.jsonl.gz')
            target.parent.mkdir(parents=True, exist_ok=True)
            with path.open('rb') as raw, gzip.open(target, 'wb') as packed:
                shutil.copyfileobj(raw, packed)
        else:
            target = data / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    print('data', data, flush=True)

    # ---- code at the pinned commit
    shutil.rmtree(repo, ignore_errors=True)
    subprocess.check_call(['git', 'clone', '-q', 'https://github.com/ttqureshi/ATML-PA4.git', str(repo)])
    subprocess.check_call(['git', '-C', str(repo), 'checkout', '-q', '--detach', COMMIT])
    subprocess.check_call(['git', '-C', str(repo), 'log', '-1', '--oneline'])
    shutil.rmtree(repo / '.git', ignore_errors=True)
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==4.57.1', 'huggingface_hub==0.36.2',
                           'accelerate', 'matplotlib', 'sentencepiece', 'protobuf', 'pytest'])

    env = os.environ.copy()
    env.update(PA4_DATA_REPO=str(data), PYTHONUNBUFFERED='1', HF_HUB_DISABLE_PROGRESS_BARS='1',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    env.pop('PA4_T1_SMOKE', None)

    # ---- resume only from this rerun's own seed dataset (never from older runs)
    out.mkdir(parents=True, exist_ok=True)
    if not SMOKE:
        for hit in root.rglob('task1_results'):
            if hit.is_dir() and 'atml-pa4-t1-v3-seed' in str(hit):
                shutil.copytree(hit, out, dirs_exist_ok=True)
                print('seeded results from', hit, flush=True)
    print('conditions already done:', sorted(p.parent.name for p in out.glob('conditions/*/summary.json')), flush=True)

    # CPU unit tests first: a broken checkout fails here in a minute, not hours in.
    rc = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-x', 'task1/tests'], cwd=repo, env=env).returncode
    print('unit tests exit', rc, flush=True)
    if rc != 0:
        raise SystemExit(rc)

    STAGES = ["baseline", "prune", "quantize", "quantize_q3m", "resources", "analyze"]
    status = 'COMPLETE'
    for stage in STAGES:
        left = BUDGET_SECONDS - (time.time() - T0)
        print(f'\n==== {stage} ==== ({left / 3600:.2f}h of budget left)', flush=True)
        if left < 600:
            status = 'PARTIAL'
            break
        cmd = [sys.executable, 'task1/run.py', stage, '--output', str(out)] + []
        t0 = time.time()
        try:
            rc = subprocess.run(cmd, cwd=repo, env=env, timeout=left).returncode
        except subprocess.TimeoutExpired:
            print('stage', stage, 'hit the session budget; finished conditions are saved', flush=True)
            status = 'PARTIAL'
            break
        print('exit', rc, f'{time.time() - t0:.0f}s', f'elapsed {(time.time() - T0) / 3600:.2f}h', flush=True)
        if rc != 0:
            status = 'FAILED'
            raise SystemExit(rc)
except BaseException:
    if status != 'PARTIAL':
        status = 'FAILED'
    (WORK / 't1_traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
    traceback.print_exc()
finally:
    print('conditions on disk:', sorted(p.parent.name for p in out.glob('conditions/*/summary.json')), flush=True)
    for bulky in (repo, data, WORK / '.cache', Path('/root/.cache')):
        shutil.rmtree(bulky, ignore_errors=True)
    print(f'TASK1 {status} after {(time.time() - T0) / 3600:.2f} h', flush=True)
