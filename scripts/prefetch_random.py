"""Compute already-declared random-search candidates in parallel, in reverse order.

This only fills the exact shared evaluator cache. The search still registers its
original deterministic sequence and counts every candidate against its 30-trial
logical budget. This is not a wall-clock benchmark. No test data is opened.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
from automl.common import TrainConfig, read_json, save_json
from automl.data import load_prepared
from automl.search import domain
from automl.training import Evaluator

EV=None


def initialize():
    global EV
    arrays,metadata=load_prepared('data/digits')
    EV=Evaluator(arrays,metadata,TrainConfig(**read_json('configs/main.json')),'runs/main',17)


def evaluate(candidate):
    r=EV.evaluate(candidate)
    return {'candidate':candidate.to_dict(),'key':r['key'],'status':r['status']}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=3)
    parser.add_argument('--start',type=int,default=10)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    space=domain()
    indexes=np.random.default_rng(args.seed).choice(len(space),size=30,replace=False)
    candidates=[space[int(i)] for i in indexes[args.start:]][::-1]
    records=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context('spawn'),initializer=initialize) as pool:
        tasks=[pool.submit(evaluate,c) for c in candidates]
        for task in as_completed(tasks):
            records.append(task.result())
            save_json(f'runs/audit/prefetch_random_seed{args.seed}.json',{
                'test_accessed':False,'selection_rule_changed':False,'records':records,
                'purpose':'Parallel execution of predeclared random candidates; exact deterministic cache only.'})
            print('Prepared random objective',len(records),'of',len(candidates),flush=True)
