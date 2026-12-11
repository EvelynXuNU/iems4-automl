"""Run the predeclared equal-budget study without opening the held-out test set."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys


def run(method, seed):
    directory = Path('runs/main') / f'{method}_seed{seed}'
    directory.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, '-m', 'automl.cli', 'search', '--method', method,
               '--budget', '30', '--seed', str(seed), '--config', 'configs/main.json',
               '--out', 'runs/main']
    with (directory / 'driver.log').open('a') as log:
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f'{method} seed {seed} failed; inspect {directory}/driver.log')
    return method, seed


if __name__ == '__main__':
    # Processes, rather than training threads, isolate BLAS thread limits.
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [pool.submit(run, method, seed)
                 for seed in (1, 2, 3) for method in ('ga', 'bo', 'random')]
        for task in as_completed(tasks):
            print('Completed', *task.result(), flush=True)
