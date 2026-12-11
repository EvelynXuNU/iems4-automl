"""Additional task-specific evidence. Never reads the held-out test file.

Run with .venv-sgd/bin/python -m scripts.extra_validation [operators|grid|winners|summary].
"""
import argparse
from dataclasses import asdict
from itertools import permutations
from pathlib import Path

import numpy as np

from automl.common import Candidate, TrainConfig, file_hash, read_json, save_json
from automl.data import load_prepared
from automl.search import Individual, genetic_search, replace_oldest
from automl.training import Evaluator, fit

OUT = Path('runs/audit')


def operators():
    age_checks = []
    for fitness in permutations([0, .25, .5, .75, 1]):
        population = [Individual(i, Candidate(16+i, 'relu'), f, age=i)
                      for i, f in enumerate(fitness)]
        _, removed = replace_oldest(population, [Individual(5, Candidate(32, 'tanh'), .5)])
        age_checks.append(removed[0].id == 4)
    # Fixed, exactly known ML-like mixed landscape; change mutation and aging pressure.
    def objective(c):
        penalty = {'relu': .13, 'sigmoid': .25, 'tanh': 0}[c.activation]
        return max(0., 1-.004*(c.batch_size-23)**2-penalty)
    records = []
    for population, offspring, mutation in [(6,3,0), (6,3,.05), (6,3,.25),
                                             (6,3,1), (6,6,.25), (10,2,.25)]:
        for seed in range(1,31):
            r = genetic_search(objective, budget=30, seed=seed, population_size=population,
                               offspring=offspring, mutation=mutation, low=16, high=31)
            records.append({'population': population, 'offspring': offspring,
                            'mutation': mutation, 'seed': seed,
                            'selected_regret': 1-r['winner_fitness'],
                            'historical_regret': 1-r['historical_best'],
                            'restarts': sum(i['origin']=='diversity_restart' for i in r['individuals']),
                            'duplicates': r['duplicate_proposals']})
    result = {'test_accessed': False, 'age_fitness_permutations': len(age_checks),
              'oldest_removed_every_time': all(age_checks), 'records': records,
              'hypothesis': 'Survival must be independent of fitness; mutation and replacement pressure affect final-population regret.',
              'interpretation': 'Ablations diagnose the specified age-based GA on a known surface; they do not tune the fixed main-study settings or prove ML optimality.'}
    save_json(OUT/'operators.json', result)
    print('Saved', OUT/'operators.json', flush=True)


def evaluator():
    arrays, meta = load_prepared('data/digits')
    return Evaluator(arrays, meta, TrainConfig(**read_json('configs/main.json')), 'runs/main', 17)


def grid():
    ev = evaluator()
    records=[]
    for b in [16,32,64,128,256,512,1024]:
        for activation in ['relu','sigmoid','tanh']:
            c=Candidate(b,activation)
            r=ev.evaluate(c)
            records.append({'candidate':c.to_dict(),'validation_f1':r['validation_f1'],
                            'clean_f1':r['validation_without_exact_train_matches_f1'],
                            'epochs':r['epochs'],'key':r['key']})
            save_json(OUT/'grid.json', {'test_accessed':False,'protocol':asdict(ev.config),
                'hypothesis':'A broad measured grid checks activation/batch trends and challenges search quality.',
                'interpretation':'21 converged configurations form a reference grid, not an oracle over all 3,027 configurations. It is diagnostic; final selections remain seed-1 GA/BO outputs.',
                'complete':len(records)==21,'records':records})
            print('Grid',len(records),c,flush=True)


def winners():
    ev=evaluator(); a=ev.arrays; records=[]
    for method in ['ga','bo']:
        run=read_json(f'runs/main/{method}_seed1/result.json')
        if not run.get('complete'): raise ValueError('Study is still running')
        c=Candidate(**run['winner']); base=ev.evaluate(c)
        _,extended=fit(a['x'][a['train']],a['y'][a['train']],c,ev.config,17,
                       validation=(a['x'][a['val']],a['y'][a['val']]), fixed_epochs=2*base['epochs'])
        save_json(OUT/f'{method}_selected_extended.json',extended)
        prefix_matches=extended['history'][:base['epochs']]==base['history']
        if not prefix_matches:
            raise RuntimeError('Fresh retraining did not reproduce the cached objective trace')
        delta=extended['validation_f1']-base['validation_f1']
        records.append({'method':method,'candidate':c.to_dict(),'epochs':base['epochs'],
            'base_f1':base['validation_f1'],'extended_f1':extended['validation_f1'],
            'f1_change':delta,'within_predeclared_threshold':abs(delta)<=.01,
            'fresh_prefix_matches_cached_trace':prefix_matches})
        save_json(OUT/'selected_convergence.json',{'test_accessed':False,'threshold':.01,
            'hypothesis':'The actual selected objectives should be stable under twice their stopping duration.',
            'records':records})
        print('Audited winner',method,delta,flush=True)


def summary():
    ev=evaluator(); runs=[]
    for seed in [1,2,3]:
        for method in ['ga','bo','random']:
            path=Path(f'runs/main/{method}_seed{seed}/result.json');r=read_json(path)
            assert r['complete'] and r['budget']==30 and r['evaluator_signature']==ev.signature
            assert len(r['trials'])==30 and len({Candidate(**t['candidate']) for t in r['trials']})==30
            assert r['settings']['low']==16 and r['settings']['high']==1024
            assert r['run_identity']['search_code']==file_hash('automl/search.py')
            assert all(c['status']=='converged' for c in r['objective_calls'])
            if method=='ga':
                assert r['settings']['population_size']==10 and r['settings']['offspring']==5
                assert r['settings']['mutation']==.25
                population=r['generations'][-1]['population']
                expected=max(population,key=lambda i:(i['fitness'],-i['id']))
                assert expected['candidate']==r['winner'] and expected['id']==r['winner_id']
                for g in r['generations']:
                    assert len(g['population'])==10
                    scores=[i['fitness'] for i in g['population']]
                    assert np.isclose(g['mean'],np.mean(scores)) and g['maximum']==max(scores)
            selected=ev.evaluate(Candidate(**r['winner']))
            assert selected['validation_f1']==r['winner_fitness']
            for t in r['trials']:
                e=ev.evaluate(Candidate(**t['candidate']))
                assert e['validation_f1']==t['fitness']
            runs.append({'method':method,'search_seed':seed,'candidate':r['winner'],
                'validation_f1':r['winner_fitness'],'historical_best':max(t['fitness'] for t in r['trials']),
                'clean_validation_f1':selected['validation_without_exact_train_matches_f1'],
                'epochs':selected['epochs'],'duplicates':r.get('duplicate_proposals',0),
                'fallbacks':sum(t.get('origin')=='duplicate_fallback' for t in r['trials']),
                'ga_restarts':sum(i['origin']=='diversity_restart' for i in r.get('individuals',[]))})
    aggregates={}
    for method in ['ga','bo','random']:
        values=[r['validation_f1'] for r in runs if r['method']==method]
        aggregates[method]={'mean':float(np.mean(values)),'sample_sd':float(np.std(values,ddof=1)),
                            'minimum':min(values),'maximum':max(values)}
    save_json(OUT/'study_summary.json',{'records':runs,'aggregate':aggregates,
        'verified_unique_objective_evaluations_per_run':30,'verified_runs':9,
        'final_selection_rule':'Use seed 1 for each method, declared before test access',
        'timing_limitation':'Shared cache and concurrent runs preclude cold-start speed claims.'})
    print('Verified all nine searches and all objective scores',flush=True)


def replay(ml_evidence):
    ev=evaluator(); audit=read_json(OUT/'selected_convergence.json');checks=[]
    for row in audit['records']:
        base=ev.evaluate(Candidate(**row['candidate']))
        extended=read_json(OUT/f"{row['method']}_selected_extended.json")
        assert base['history']==extended['history'][:base['epochs']]
        row['fresh_prefix_matches_cached_trace']=True
        checks.append({'name':row['method']+'_selected','epochs_replayed_exactly':base['epochs']})
    for row in read_json(Path(ml_evidence)/'summary.json')['experiments']['convergence']['probes']:
        c=Candidate(**row['candidate']);base=ev.evaluate(c)
        extended=read_json(Path(ml_evidence)/f'extended_{c.batch_size}_{c.activation}.json')
        assert base['history']==extended['history'][:base['epochs']]
        checks.append({'name':str(c),'epochs_replayed_exactly':base['epochs']})
    save_json(OUT/'selected_convergence.json',audit)
    save_json(OUT/'trace_replay.json',{'all_exact':True,'checks':checks,
        'purpose':'Independent fresh longer-training runs reproduce cached objective histories up to stopping; validates deterministic reuse on real models.',
        'test_accessed':False})
    print('Verified five exact objective-history replays',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('suite',choices=['operators','grid','winners','summary','replay'])
    p.add_argument('--ml-evidence',default='runs/evidence_momentum/validation/ml')
    args=p.parse_args()
    if args.suite=='replay': replay(args.ml_evidence)
    else: globals()[args.suite]()
