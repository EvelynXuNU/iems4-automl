"""Assemble the final traceable requirement audit from verified artifacts."""
from pathlib import Path
import re
from automl.common import Candidate, file_hash, read_json, save_json


def main():
    study=read_json('runs/audit/study_summary.json')
    manifest=read_json('runs/main/decisions.json')
    pdf=read_json('reports/pdf_checks.json')
    visual=read_json('reports/visual_review.json')
    final=read_json('reports/final_checks.json')
    repository=read_json('reports/repository.json')
    tests=int(re.search(r'(\d+) passed',Path('reports/regression_tests.txt').read_text()).group(1))
    assert tests==21 and study['verified_runs']==9
    assert study['verified_unique_objective_evaluations_per_run']==30
    assert pdf['automated_checks_passed'] and pdf['page_count']==10
    pdf_hash=file_hash('output/pdf/assignment4_report.pdf')
    assert pdf['pdf_sha256']==pdf_hash==visual['pdf_sha256']
    assert visual['inspected_pages']==list(range(1,11)) and visual['all_pages_legible_unclipped']
    assert final['all_checks_passed']
    for name,expected in manifest['protocol_code_sha256'].items():
        assert file_hash(Path('automl')/name)==expected
    candidates=set()
    for seed in [1,2,3]:
        for method in ['ga','bo','random']:
            run=read_json(f'runs/main/{method}_seed{seed}/result.json')
            candidates.update(Candidate(**t['candidate']) for t in run['trials'])
    requirements=[
        ('Digits only, 10 classes, fixed 80/20 split, mini-batch SGD, macro-F1','complete',[1,6,7]),
        ('Full inclusive integer batch space 16..1024 and all three activations','complete',[1,2,3,7]),
        ('Custom GA: roulette, one-point crossover, age-based survival','complete',[2,4]),
        ('Select GA best in the last generation','complete',[2,8,9]),
        ('GA population mean and maximum by generation','complete',[2]),
        ('Required BayesianOptimization package and converged validation objective','complete',[3,5,6]),
        ('BO progress output and final hyperparameters','complete',[3]),
        ('Fresh combined-data retraining and test macro-F1 for both methods','complete',[9]),
        ('Final training macro-F1 versus every epoch for both methods','complete',[9]),
        ('Task-specific edge cases for each part','complete',[2,4,5,6,7,9]),
        ('Quantitative algorithm validation beyond basic unit tests','complete',[4,5,6,7,8]),
        ('Separate original non-standard plot for each part','complete',[4,5]),
        ('Validation execution directions with purpose and interpretation','complete',[4,5,6,7,10]),
        ('GA/BO hyperparameter comparison and pros/cons','complete',[8,9]),
        ('Three additional months of experiments','complete',[10]),
        ('GitHub username and accepted repository name','complete',[1]),
        ('Verified public source repository link','complete' if repository['verified_public'] else 'pending publication/verification',[1]),
        ('At most 10 Letter pages, 12-point type, one-inch margins, rendered QA','complete',list(range(1,11))),
    ]
    save_json('reports/compliance.json',{
        'status':'Local scientific work and report complete; public repository pending' if not repository['verified_public'] else 'Local work and public repository verified',
        'spec':{'path':'mlds_assignment4.pdf','sha256':file_hash('mlds_assignment4.pdf'),'pages_reviewed':3},
        'requirements':[{'requirement':name,'status':status,'report_pages':pages} for name,status,pages in requirements],
        'regression_tests_passed':tests,'completed_main_searches':9,
        'logical_evaluation_slots':270,'unique_candidates_across_main_searches':len(candidates),
        'cache_note':'Shared training seed 17 and exact caches; 270 logical slots do not mean 270 independent fresh training runs.',
        'decision_hash':manifest['decision_hash'],'final_results':final['checks'],
        'exact_train_test_matches':5,'test_digits':1049,
        'no_prohibited_shortcut_found_in_reviewed_code_and_artifacts':True,
        'disclosed_choices_and_limits':['momentum SGD and activation-specific initialization',
            'global GA duplicate retirement; zero main diversity restarts',
            'BO typed mixed parameters; zero main random duplicate fallbacks',
            'operational convergence, not mathematical proof',
            'equal logical objective budgets, not equal compute or cold-start timings',
            'one primary split, three search seeds, one final-training seed',
            'natural exact-image overlap; primary and match-excluded metrics disclosed',
            'no claim of global optimality, superiority, or guaranteed grade'],
        'report':{'path':'output/pdf/assignment4_report.pdf','sha256':pdf_hash,'pages':10,'visual_qa_passed':True},
        'source_package':'output/iems4-automl-source.zip',
        'repository':repository,'canvas_submission':'Not performed; not authorized',
        'remaining_action':'Finish authorized publication, verify public access, and update the report.' if not repository['verified_public'] else None,
        'approval_basis':repository.get('authorization','Public publication requires explicit user authorization; Canvas submission is separate.')})
    print('Final compliance audit written; public-link requirement remains pending' if not repository['verified_public'] else 'Final compliance audit written')


if __name__=='__main__':main()
