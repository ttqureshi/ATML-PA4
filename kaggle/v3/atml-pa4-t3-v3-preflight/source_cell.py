import gzip, json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

START = time.time()
COMMIT = "c736b4a49d2e56814205b5dca0c38445cb7d267e"                 # exact task3 commit; preflight and full run use the same code
SMOKE = True                     # True = preflight at tiny scale with the real models
BUDGET_SECONDS = int(1.5 * 3600)           # Kaggle hard limit is 12 h; leave time to save outputs
OUT_OF_BUDGET = 75                    # run.py exit code when PA4_DEADLINE is reached
WORK = Path('/kaggle/working')
SEED_NAME = 'atml-pa4-t3-v3-seed'

run_log = WORK / 't3_run.log'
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
results = repo / ('results/task3_smoke' if SMOKE else 'results/task3')
ckpts = repo / ('checkpoints/task3_smoke' if SMOKE else 'checkpoints/task3')
bank_dst = data / 'data' / 'prefix_banks' / 'prefix_banks_locked.jsonl.gz'
OUT_RESULTS = WORK / ('task3_smoke_results' if SMOKE else 'task3_results')
OUT_ADAPTERS = WORK / ('task3_smoke_adapters' if SMOKE else 'task3_adapters')


def save_outputs():
    if results.exists():
        shutil.rmtree(OUT_RESULTS, ignore_errors=True)
        shutil.copytree(results, OUT_RESULTS)
    if ckpts.exists():
        shutil.rmtree(OUT_ADAPTERS, ignore_errors=True)
        shutil.copytree(ckpts, OUT_ADAPTERS, ignore=shutil.ignore_patterns('merged'))
    if bank_dst.exists() and not SMOKE:
        (WORK / 'prefix_banks').mkdir(exist_ok=True)
        for f in bank_dst.parent.iterdir():
            if f.is_file():
                shutil.copy2(f, WORK / 'prefix_banks' / f.name)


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
                           'accelerate', 'peft==0.14.0', 'datasets>=3,<5', 'matplotlib', 'sentencepiece', 'protobuf', 'pytest'])
    subprocess.call([sys.executable, '-m', 'pip', 'uninstall', '-y', 'torchao'])  # peft 0.14 + Kaggle torchao clash

    # ---- resume only from this rerun's own seed dataset (never from older runs)
    if not SMOKE:
        for hit in root.rglob('task3_results'):
            if hit.is_dir() and SEED_NAME in str(hit):
                shutil.copytree(hit, results, dirs_exist_ok=True)
                print('seeded results from', hit, flush=True)
        for hit in root.rglob('task3_adapters'):
            if hit.is_dir() and SEED_NAME in str(hit):
                shutil.copytree(hit, ckpts, dirs_exist_ok=True)
                print('seeded adapters from', hit, flush=True)
        for hit in root.rglob('prefix_banks'):
            if hit.is_dir() and SEED_NAME in str(hit):
                bank_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(hit, bank_dst.parent, dirs_exist_ok=True)
                print('seeded prefix banks from', hit, flush=True)

    env = os.environ.copy()
    env.update(PA4_DATA_REPO=str(data), PYTHONUNBUFFERED='1', HF_HUB_DISABLE_PROGRESS_BARS='1',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', PA4_DEADLINE=str(START + BUDGET_SECONDS))
    env['PA4_SMOKE'] = '1'

    STAGES = ["unit", "prefix_banks", "smoke", "baseline", "distill", "merge", "align", "eval", "analyze"]
    done_file = results / 'stages_done.json'
    done = json.loads(done_file.read_text()) if done_file.exists() else []
    status = 'COMPLETE'
    for stage in STAGES:
        if stage in done:
            print('\n====', stage, '(done in an earlier session) ====', flush=True)
            continue
        left = START + BUDGET_SECONDS - time.time()
        if left < 300:
            status = 'PARTIAL'
            break
        print('\n====', stage, f'({left / 3600:.2f} h left) ====', flush=True)
        t0 = time.time()
        try:
            # CPU unit tests always check the real (non-smoke) configuration.
            stage_env = {k: v for k, v in env.items() if k != 'PA4_SMOKE'} if stage == 'unit' else env
            stage_args = [] if stage == 'unit' else ["--smoke"]
            rc = subprocess.run([sys.executable, 'task3/run.py', stage] + stage_args, cwd=repo, env=stage_env, timeout=left).returncode
        except subprocess.TimeoutExpired:
            rc = OUT_OF_BUDGET
        print('exit', rc, f'{time.time() - t0:.0f}s', flush=True)
        if rc == OUT_OF_BUDGET:
            status = 'PARTIAL'
            break
        if rc != 0:
            status = 'FAILED'
            raise SystemExit(rc)
        done.append(stage)
        results.mkdir(parents=True, exist_ok=True)
        done_file.write_text(json.dumps(done))
        save_outputs()
except BaseException:
    if status != 'PARTIAL':
        status = 'FAILED'
    (WORK / 't3_traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
    traceback.print_exc()
finally:
    try:
        save_outputs()
    except Exception:
        traceback.print_exc()
    for bulky in (repo, data, WORK / '.cache', Path('/root/.cache')):
        shutil.rmtree(bulky, ignore_errors=True)
    print(f'TASK3 {status} after {(time.time() - START) / 3600:.2f} h', flush=True)
