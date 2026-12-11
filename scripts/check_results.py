"""Verify frozen final results using saved predictions, never raw held-out images."""
from pathlib import Path
from dataclasses import asdict
import numpy as np

from automl.common import Candidate, TrainConfig, digest, file_hash, read_json, save_json
from automl.data import load_prepared
from automl.training import evaluate_predictions, predict_saved_model


def main():
    manifest=read_json('runs/main/decisions.json')
    assert digest({k:v for k,v in manifest.items() if k!='decision_hash'})==manifest['decision_hash']
    arrays,meta=load_prepared('data/digits')
    assert manifest['data_sha256']==meta['prepared_sha256']
    assert manifest['config']==asdict(TrainConfig(**read_json('configs/main.json')))
    ledger=read_json('runs/final/test_access.json')
    assert ledger['decision_hash']==manifest['decision_hash']
    checks=[]
    for method,selection in manifest['selections'].items():
        r=read_json(f'runs/final/{method}_final.json')
        assert r['decision_hash']==manifest['decision_hash']
        assert r['epochs']==selection['fixed_epochs'] and r['status']=='fixed_epochs'
        assert r['candidate']==selection['candidate']
        assert all('validation_f1' not in h for h in r['history'])
        with np.load(f'runs/final/{method}_test_predictions.npz',allow_pickle=False) as saved:
            diagnostics=evaluate_predictions(saved['y'],saved['predictions'])
            assert diagnostics==r['test']
            assert len(saved['y'])==r['test_examples']
            overlap=saved['exact_training_match']
            assert int(overlap.sum())==r['test_examples_with_exact_training_match']
            if (~overlap).any():
                assert evaluate_predictions(saved['y'][~overlap],saved['predictions'][~overlap])==r['test_without_exact_training_matches']
        source=read_json(manifest['sources'][method]['path'])
        assert file_hash(manifest['sources'][method]['path'])==manifest['sources'][method]['sha256']
        assert source['winner']==selection['candidate']
        if method=='ga':
            best=max(source['generations'][-1]['population'],key=lambda i:(i['fitness'],-i['id']))
            assert best['candidate']==selection['candidate']
        predictions=predict_saved_model(f'runs/final/{method}_model.npz',arrays['x'])
        train_diagnostics=evaluate_predictions(arrays['y'],predictions)
        assert np.isclose(train_diagnostics['macro_f1'],r['train_f1'],atol=1e-12)
        checks.append({'method':method,'candidate':selection['candidate'],
            'test_macro_f1_independently_recomputed':diagnostics['macro_f1'],
            'training_curve_endpoint_matches_saved_weights':True,
            'source_selection_matches_manifest':True,'epochs_match_frozen_rule':True})
    save_json('reports/final_checks.json',{'checks':checks,'raw_test_file_loaded':False,
        'held_out_labels_source':'predictions saved by the final command, after freeze',
        'all_checks_passed':True})
    print(checks)


if __name__=='__main__':main()
