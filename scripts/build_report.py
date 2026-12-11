"""Build the 10-page report from measured artifacts, without opening raw test data.

Use the bundled PDF Python runtime (ReportLab, pdfplumber, pypdf).
First run report_figures.py with the scientific environment.
"""
from pathlib import Path
import json
import re

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/pdf/assignment4_report.pdf'
WIDTH=468
STYLE=ParagraphStyle('body',fontName='Times-Roman',fontSize=12,leading=14.5,
                     spaceAfter=7,allowWidows=0,allowOrphans=0)
BOLD=ParagraphStyle('heading',parent=STYLE,fontName='Times-Bold',spaceBefore=3,spaceAfter=8)
CODE=ParagraphStyle('code',parent=STYLE,fontName='Courier',leading=14,spaceAfter=4)
STORY=[]
PAGE_HEIGHTS=[]


def read(path):
    target=ROOT/path
    if not target.exists() and str(path).startswith('runs/evidence_momentum/validation/ml/'):
        target=ROOT/str(path).replace('runs/evidence_momentum/validation/ml/', 'runs/evidence/validation/ml/', 1)
    return json.loads(target.read_text())
def p(text,bold=False): return Paragraph(text,BOLD if bold else STYLE)
def code(text): return Paragraph(text.replace('&','&amp;').replace('<','&lt;').replace(' ','&nbsp;').replace('\n','<br/>'),CODE)
def table(rows,widths=None):
    rows=[[p(str(cell)) for cell in row] for row in rows]
    t=Table(rows,colWidths=widths,hAlign='LEFT')
    t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),
        ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e8edf2')),
        ('LINEBELOW',(0,0),(-1,0),.5,colors.HexColor('#8394a4')),
        ('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4),
        ('TOPPADDING',(0,0),(-1,-1),2),('BOTTOMPADDING',(0,0),(-1,-1),2)]))
    return t
def figure(name,height): return Image(str(ROOT/f'reports/figures/{name}.png'),width=WIDTH,height=height*72)
def page(title,items):
    if STORY: STORY.append(PageBreak())
    contents=[p(title,True)]+items
    height=sum(x.wrap(WIDTH,10000)[1]+x.getSpaceBefore()+x.getSpaceAfter() for x in contents)
    PAGE_HEIGHTS.append({'title':title,'estimated_height_points':height})
    if height>623: raise ValueError(f'Page overflows: {title}: {height:.1f} points')
    STORY.extend(contents)
def f(v):return f'{v:.4f}'
def act(c):return {'relu':'ReLU','sigmoid':'sigmoid','tanh':'tanh'}[c['activation']]


def main():
    OUT.parent.mkdir(parents=True,exist_ok=True)
    ga=read('runs/main/ga_seed1/result.json');bo=read('runs/main/bo_seed1/result.json')
    study=read('runs/audit/study_summary.json');ml=read('runs/evidence_momentum/validation/ml/summary.json')['experiments']
    synth=read('runs/evidence/validation/synthetic/summary.json')
    ops=read('runs/audit/operators.json');mechanics=read('runs/evidence/validation/mechanics.json')
    selected=read('runs/audit/selected_convergence.json')['records']
    finals={m:read(f'runs/final/{m}_final.json') for m in ['ga','bo']}
    manifest=read('runs/main/decisions.json')
    parent_probabilities=[i['fitness']/sum(v['fitness'] for v in g['population'])
                          for g in ga['generations'] for i in g['population']]
    repo_status=ROOT/'reports/repository.json'
    repository=read('reports/repository.json') if repo_status.exists() else {
        'username':'EvelynXuNU','name':'iems4-automl',
        'url':'https://github.com/EvelynXuNU/iems4-automl','verified_public':False}
    repo_line=(f'Repository: <b>{repository["name"]}</b>. Public source: <link href="{repository["url"]}">{repository["url"]}</link>.'
        if repository['verified_public'] else
        f'Prepared repository name: {repository["name"]}. Intended URL: {repository["url"]}. '
        '<b>Review copy: publication and verification of public access are pending.</b>')

    page('Assignment 4 - AutoML: validation of GA and Bayesian search',[
        p(f'GitHub username: <b>{repository["username"]}</b>. {repo_line}'),
        p('Task and data. Classify digits 0-9 from the supplied Assignment 3 FEMNIST data, using macro-averaged F1 over all ten classes. The supplied files contain client records rather than the four filenames printed in the assignment. The training file has 31,825 images and 62 labels; LEAF\'s original mapping [1] confirms that 0-9 represent digits. Filtering leaves 9,517 images from 100 clients.'),
        p('The fixed, stratified image-level split (seed 2026) contains 7,613 training and 1,904 validation images. Test data was excluded from preparation, calibration, search, and validation experiments. The final command accesses it only after the decision manifest is frozen. Images are 28 x 28 floats in [0,1]; a fixed 1-x transform makes ink positive. No preprocessing was fitted on the test set.'),
        table([['Fixed component','Value / policy'],
            ['Architecture','784 inputs, 64 hidden units, 10 softmax outputs'],
            ['Training','Cross-entropy; mini-batch SGD; learning rate 0.05'],
            ['Optimizer settings','Momentum 0.9, no Nesterov momentum, alpha 0'],
            ['Search space','Every integer B from 16 to 1024; ReLU, sigmoid, tanh'],
            ['Shared randomness','Training seed 17; search seeds 1, 2, 3'],
            ['Study and selection','30 evaluations per method per seed; select seed 1'],
            ['Final retraining','Fresh models; all 9,517 examples; seed 101']], [142,326]),
        p('Macro-F1 averages the ten per-class harmonic means of precision and recall; undefined per-class values are zero. A missing predicted class therefore cannot disappear from the metric. Each candidate is trained from scratch. Scikit-learn supplies the neural network, which the spec permits; the GA is implemented directly with NumPy, without a specialized GA library.'),
        p('Exact-image audit: 20 extra copies, six validation examples matching training images, and zero conflicting-label groups. The primary split remains fixed; candidate scores are also measured on the 1,898 validation images without exact training matches. Writer-disjoint sensitivity is reported separately (page 7).')])

    page('1. Genetic Algorithm: method, edge cases, and required plot',[
        p('A chromosome is [B, activation]. Ten distinct initial candidates are sampled uniformly. Roulette selection samples two parents with replacement, proportional to validation fitness. The single internal crossover point exchanges the activation genes; one of the two children is selected at random. Each gene mutates independently with probability 0.25; mutation samples from the full valid integer or categorical domain.'),
        p(f'Each generation produces five children. Incumbents age by one; the five oldest are removed, breaking ties by earlier birth ID. Newborns start at zero. Fitness has no role in survival; there is no historical-best elitism. All-zero roulette fitness becomes uniform; invalid fitness aborts. Seed-1 parent probabilities span {min(parent_probabilities):.4f}-{max(parent_probabilities):.4f}, close to uniform 0.1: these similar F1 values produce weak selection pressure.'),
        figure('ga_population',2.8),
        p('Figure 1. Mean and maximum fitness of the actual population at every generation, for the preselected seed-1 run. Generation 0 is the initial population. These are population statistics, not an accumulated historical maximum.'),
        p(f'The last-generation winner is <b>B={ga["winner"]["batch_size"]}, {act(ga["winner"])}</b>, validation macro-F1 <b>{f(ga["winner_fitness"])}</b>; historical best is {f(ga["historical_best"])}. The final population, winner ID, parentage, and every individual\'s age are retained in result.json.'),
        p('Duplicate genomes are rejected globally before evaluation. After 100 failed genetic proposals for one child, a uniformly sampled unseen genome is inserted and logged as a diversity restart. This choice permanently excludes previously evaluated genomes, including retired elites; it changes ordinary GA dynamics and can increase final-population regret. It prevents stalled searches without charging duplicate evaluations. The final generation is complete here; the implementation also records partial last generations when budgets require them.')])

    progress=[['Trial','B','Activation','Validation macro-F1']]
    progress += [[t['evaluation'],t['candidate']['batch_size'],act(t['candidate']),f"{t['fitness']:.5f}"] for t in bo['trials']]
    # Compact table uses full 12-point text and leading; no type reduction.
    progress_table=table(progress,[48,70,110,240])
    progress_table.setStyle(TableStyle([('TOPPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),0)]))
    page('2. Bayesian Optimization: method and complete seed-1 progress',[
        p('The required BayesianOptimization package [2], pinned to 3.1.0, uses a typed integer B and one-hot categorical activation. Six unique random evaluations initialize an ARD Matern-2.5 Gaussian process; expected improvement uses xi=0.005, alpha=0.000001, and normalized targets. Separate length scales avoid imposing an activation order or equating the raw batch interval with categorical distances.'),
        progress_table,
        p(f'Final choice: <b>B={bo["winner"]["batch_size"]}, {act(bo["winner"])}</b>, macro-F1 <b>{f(bo["winner_fitness"])}</b>. The table lists all 30 unique evaluations at CLI F1 precision. Original package console output, including its extra digits and repeated final checkpoint line, is retained in evidence/main/bo_seed1/progress.log.')])

    ablations=[['Population / children','Mutation','Final regret','Historical regret']]
    for setting in [(6,3,0),(6,3,.05),(6,3,.25),(6,3,1),(6,6,.25),(10,2,.25)]:
        rows=[r for r in ops['records'] if (r['population'],r['offspring'],r['mutation'])==setting]
        ablations.append([f'{setting[0]} / {setting[1]}',setting[2],f(sum(r['selected_regret'] for r in rows)/30),f(sum(r['historical_regret'] for r in rows)/30)])
    page('GA validation: genealogy and controlled selection-pressure changes',[
        figure('ga_genealogy',3.1),
        p('Figure 2 (original GA plot). Each dot is an individual alive in a generation. Lines link parent and child birth points, color shows fitness, and area shows age. This connects inheritance, retention, and fitness loss in the actual optimization task.'),
        p(f'Age/fitness intervention. All {ops["age_fitness_permutations"]} permutations of five fitness values were assigned to a fixed age ordering. The oldest individual was removed in every case, including when it had the highest fitness. In 100,000 roulette draws, maximum probability error was {mechanics["maximum_probability_error"]:.5f}; the all-zero uniform case error was {mechanics["zero_fitness_maximum_error"]:.5f}.'),
        table(ablations,[150,75,120,123]),
        p('Each row averages 30 search seeds, with 30 evaluations on an exact 48-point surface: f=max(0, 1-0.004(B-23)^2-c), where c is 0.13 for ReLU, 0.25 for sigmoid, and 0 for tanh. Regret is 1 minus selected fitness. Altering mutation and replacement pressure changes retention; low historical regret does not imply a good final population. These interventions validate behavior and expose a limitation. They did not change the predeclared main-study settings.')])

    ref=[['Search','Synthetic regret','ML regret (B=16-18)']]
    restricted=ml['restricted_ml_oracle']
    for method in ['ga','bo','random']:
        values=[r['regret'] for r in restricted['records'] if r['method']==method]
        ref.append([method.upper(),f(synth['aggregate'][method]['mean_regret']),f(sum(values)/len(values))])
    bo_row=next(r for r in study['records'] if r['method']=='bo' and r['search_seed']==1)
    page('BO validation: mixed-domain atlas, known optima, and edge cases',[
        figure('bo_atlas',3.8),
        p('Figure 3 (original BO plot). The atlas aligns batch size, activation, score color, and proposal chronology; numbers mark incumbent improvements. The lower panel contrasts all observations with the incumbent. It reveals which activation regions were explored and whether late samples improved the result.'),
        table(ref,[100,175,193]),
        p('Means use three search seeds. The synthetic reference exhausts 48 points and gives each search 18 evaluations; BO recovered the exact optimum 3/3 times. The real-ML reference exhausts nine converged models (three activations at B=16,17,18), then allows six evaluations per search. BO and random both recovered that optimum 3/3; GA did so 1/3. Narrow-domain success does not prove full-domain optimality.'),
        p(f'BO edge cases. Integer and one-hot kernel transforms avoid fractional batches and false category order [2]. A six-point exhaustive mixed-domain test covers both batch endpoints and all activations. Flat fitness completed ten distinct evaluations. Duplicate suggestions retry ten times, then sample an unseen point, recording the fallback. Seed 1 logged {bo_row["duplicates"]} duplicate suggestions and {bo_row["fallbacks"]} fallback evaluations. Failed or capped training is rejected, so the surrogate only receives converged fitnesses.')])

    conv=[['Configuration','Epochs','Base F1','Doubled F1','Change']]
    for r in ml['convergence']['probes']:
        conv.append([f'{r["candidate"]["batch_size"]} / {act(r["candidate"])}',r['base_epochs'],f(r['base_f1']),f(r['extended_f1']),f(r['f1_change'])])
    for r in selected:
        conv.append([f'{r["method"].upper()} selected',r['epochs'],f(r['base_f1']),f(r['extended_f1']),f(r['f1_change'])])
    page('Shared ML validation: convergence and negative controls',[
        p('Operational convergence uses full-training cross-entropy, rather than selecting the largest validation score across epochs. After at least 100 epochs, compare means of the preceding and recent 25-epoch windows. Their difference must be at most t=0.0005+0.002*abs(previous mean), and the recent loss range at most 2t. Five consecutive checks must satisfy both conditions. Fitness is the validation macro-F1 at that stopping epoch.'),
        p('The cap is 4,000 epochs. Reaching it is a failure to establish convergence, never a valid BO objective. Protocol settings were calibrated on training/validation data; earlier pilot and capped smoke scores are excluded. A persistent RandomState object preserves shuffle progression and SGD momentum across partial_fit epochs. Activation-specific initialization scaling is retained. Cache identity binds data, candidate, all training settings, seed, numerical-library versions, and training-code checksum.'),
        table(conv,[140,55,88,100,85]),
        p('Longer-training intervention. Retrain each boundary/activation probe and selected candidate for twice its stopping duration, from the same seed. All five runs exactly reproduced their cached histories up to stopping. The predeclared material-change threshold is absolute macro-F1 0.01. All changes stay within it; boundary-probe rankings remain unchanged (Spearman correlation 1). Loss still decreases: these are operationally stable scores, not proof of mathematical convergence. Small advantages below this tolerance need caution.'),
        p('Tiny balanced subset. Fix 12 examples per digit, B=32/ReLU, and 400 epochs. Training macro-F1 reached 1.0000 against the diagnostic target 0.98. This validates optimization capacity and label/prediction alignment; it does not measure generalization.'),
        p(f'Permuted-label negative control. Shuffle training labels, retain true validation labels, and train B=128/ReLU for 150 epochs. Training F1={f(ml["shuffled_labels"]["train_f1"])} but validation F1={f(ml["shuffled_labels"]["validation_f1"])}. A 500-permutation chance reference has mean {f(ml["shuffled_labels"]["null_mean"])} and 99th percentile {f(ml["shuffled_labels"]["null_99th_percentile"])}. No above-chance flag appeared. This challenges leakage; it cannot exclude every leakage mechanism.'),
        p('These learning experiments are evidence for both GA and BO because both call the identical evaluator. Twenty-one software regression tests separately protect operator invariants, deterministic training, malformed candidates, cache separation, interrupted SGD, protocol checks before data loading, and the frozen synthetic final workflow; they supplement the scientific experiments.')])

    seeds=[['Probe','Seed 1','Seed 2','Seed 3','Range']]
    for b,a in [(16,'relu'),(128,'tanh'),(1024,'sigmoid')]:
        scores=[r['validation_f1'] for r in ml['training_seed_sensitivity']['records'] if r['candidate']=={'batch_size':b,'activation':a}]
        seeds.append([f'{b} / {act({"activation":a})}',*[f(v) for v in scores],f(max(scores)-min(scores))])
    writer=ml['writer_disjoint']
    page('Task-specific robustness: batch landscape, randomness, writers',[
        figure('grid',2.5),
        p('Figure 4. Every cell is a separately converged objective evaluation on the same fixed split and training seed. The 21-point measured grid covers batch extremes, intermediate scales, and every activation. It challenges search quality beyond the narrow nine-point oracle; it is not an exhaustive 3,027-point optimum. Grid results are diagnostic and do not replace either method\'s seed-1 selection.'),
        table(seeds,[140,82,82,82,82]),
        p('Training-seed intervention. Repeat preselected probes with seeds 1, 2, 3, holding data and protocol fixed. All nine replications converged. These ranges quantify ordinary training randomness; the original search comparison is conditional on seed 17, not evidence of seed-independent superiority.'),
        p(f'Writer-disjoint intervention. Hold out 20% of writers (split seed 2026): {writer["group_train_examples"]} training images and {writer["group_validation_examples"]} validation images, with zero overlapping writers. For B=128/ReLU, macro-F1 falls from pooled {f(writer["pooled_validation_f1"])} to writer-disjoint {f(writer["group_validation"]["macro_f1"])}. Per-class F1 ranges from {min(writer["group_validation"]["per_class_f1"]):.4f} to {max(writer["group_validation"]["per_class_f1"]):.4f}; the full confusion matrix is retained. Unequal sample counts and changed composition prevent attributing the difference solely to writer shift.'),
        p('Exact-duplicate sensitivity. The fixed split includes six validation images with exact training matches. Page 8 reports both primary and cleaned validation scores for every selected configuration. This small overlap is disclosed, not silently deleted after seeing performance. Hashing detects exact equality only; writer overlap and near-duplicate handwriting remain distinct limitations.')])

    study_rows=[['Method / seed','B','Act.','F1','Clean F1','Epochs']]
    for r in study['records']:
        study_rows.append([f'{r["method"].upper()} / {r["search_seed"]}',r['candidate']['batch_size'],act(r['candidate']),f(r['validation_f1']),f(r['clean_validation_f1']),r['epochs']])
    aggregates=study['aggregate']
    page('Repeated full-domain search: equal budgets and variability',[
        figure('repeated_search',2.7),
        p('Figure 5. Three-seed mean best-observed F1; bands span minima/maxima. GA crosses show final-population selections. Each run receives 30 unique converged evaluations under identical data, training seed, and protocol.'),
        table(study_rows,[110,45,70,80,85,78]),
        p('Selected-score means (sample SD across search seeds): '+ '; '.join(f'{m.upper()} {aggregates[m]["mean"]:.4f} ({aggregates[m]["sample_sd"]:.4f})' for m in ['ga','bo','random'])+'. Three seeds describe variability, not statistical significance. The measured grid can outperform stochastic search; global optimality is not established.'),
        p(f'Seed 1 chooses ReLU for both: GA B={ga["winner"]["batch_size"]}, BO B={bo["winner"]["batch_size"]}. GA handles irregular mixed objectives and parallel fitness evaluation, but aging can discard elites. BO guides expensive evaluations using past scores, but adds surrogate overhead and kernel/acquisition sensitivity. Random search is competitive here; superiority is not established. Shared caches and concurrent execution preclude cold-start speed claims.')])

    final_rows=[['Method','B / activation','Epochs','Test macro-F1']]
    for m,r in finals.items(): final_rows.append([m.upper(),f'{r["candidate"]["batch_size"]} / {act(r["candidate"])}',r['epochs'],f"{r['test']['macro_f1']:.5f}"])
    unmatched={m:(f"{r['test_without_exact_training_matches']['macro_f1']:.5f}"
                  if r['test_without_exact_training_matches'] is not None else 'undefined')
               for m,r in finals.items()}
    page('Frozen final evaluation: fresh combined-data models',[
        p(f'Decisions were frozen before test access (manifest hash begins {manifest["decision_hash"][:16]}). Search seed 1 was preselected; seeds 2 and 3 were stability evidence. Both models start fresh with final seed 101 and use all 9,517 training-plus-validation examples. The duration rule, fixed before test access, uses the same number of full-data epochs as each selected convergence run; no test-driven stopping or checkpoint choice occurs.'),
        figure('final_training',3),
        p('Figure 6. Training macro-F1 versus every full combined-data epoch for both selected configurations. These curves contain no test or validation feedback. Final duration is fixed rather than claiming a newly measured convergence point on the larger dataset.'),
        table(final_rows,[65,190,75,138]),
        p(f'The held-out digit test subset contains {finals["ga"]["test_examples"]} examples. The final command writes a test-access ledger before loading it, then retains numeric model weights, exact predictions, per-class F1, and confusion matrices. The final metrics were independently recomputed from those saved predictions. Identical reruns reuse saved results. No search or model/protocol decision was changed in response to these test scores.'),
        p(f'Post-freeze exact-image audit found {finals["ga"]["test_examples_with_exact_training_match"]} test examples matching combined training images. Excluding matches gives macro-F1 GA {unmatched["ga"]}, BO {unmatched["bo"]}. This reporting-only sensitivity analysis leaves primary scores and frozen training unchanged. The primary test difference is only {abs(finals["ga"]["test"]["macro_f1"]-finals["bo"]["test"]["macro_f1"]):.6f}; one test set and one final seed do not establish superiority.')])

    page('Reproduction, limitations, and the additional three months',[
        p('From the repository root, create and activate a Python virtual environment (README gives commands). Put the original course train_data.npy and test_data.npy under Assignment3-data/; raw data is excluded. The validated Python 3.9.6 environment uses NumPy 2.0.2, scikit-learn 1.6.1, SciPy 1.13.1, and bayesian-optimization 3.1.0. All versions are recorded in requirements-lock.txt.'),
        code('python -m pip install -r requirements-lock.txt\npython -m pip install -e . --no-deps\npython -m automl.cli prepare\npython -m pytest -q'),
        p('The all suite runs mechanics, synthetic recovery, and all ML experiments described on pages 4-7. Extra operators and grid commands run the 120 aging interventions, 180 GA ablations, and 21-point batch landscape. README documents every hypothesis and interpretation.'),
        code('python -m automl.cli validate --suite all \\\n  --out runs/evidence --config configs/main.json\npython -m scripts.extra_validation operators\npython -m scripts.extra_validation grid\npython scripts/run_study.py\npython -m scripts.extra_validation winners\npython -m scripts.extra_validation replay \\\n  --ml-evidence runs/evidence/validation/ml\npython -m scripts.extra_validation summary'),
        p('After reviewing validation, freeze and evaluate once. Saved evidence/ contains results and logs; fresh execution regenerates runs/. Report and plot source are in scripts/.'),
        code('python -m automl.cli freeze \\\n  runs/main/ga_seed1/result.json \\\n  runs/main/bo_seed1/result.json --out runs/main\npython -m automl.cli final'),
        p('<b>With three more months:</b> month 1, use nested writer-aware validation and many training/search seeds to quantify selection bias. Month 2, measure a denser batch/activation reference, extend convergence audits, and compare equal-update, equal-epoch, and equal-compute budgets. Month 3, investigate near-duplicates and writer shift, and pre-register a separately authorized fresh test evaluation. Ablate GA duplicate retirement and BO kernel assumptions without reusing this test set for decisions.'),
        p('Limits: operational convergence, three search seeds, one primary split, exact-only duplicate detection, and no independent external evaluation. Conclusions remain conditional on this model, data split, seed policy, and evaluation budget.'),
        p('References: [1] Caldas et al., LEAF (2018), arXiv:1812.01097; <link href="https://github.com/TalwalkarLab/leaf/blob/master/data/femnist/preprocess/data_to_json.py">original digit mapping</link>. [2] <link href="https://github.com/bayesian-optimization/BayesianOptimization">BayesianOptimization</link>, v3.1.0. [3] Course Assignment 4, pages 1-3, and supplied data README.')])

    def footer(canvas,doc):
        canvas.setFont('Times-Roman',12)
        canvas.drawString(72,76,'Assignment 4 - AutoML')
        canvas.drawRightString(540,76,str(doc.page))
    doc=BaseDocTemplate(str(OUT),pagesize=letter,rightMargin=72,leftMargin=72,
                         topMargin=72,bottomMargin=88,title='Assignment 4 - AutoML',
                         author=repository['username'])
    frame=Frame(72,88,468,632,leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)
    doc.addPageTemplates(PageTemplate(id='report',frames=[frame],onPage=footer))
    doc.build(STORY)
    (ROOT/'reports/page_layout.json').write_text(json.dumps(PAGE_HEIGHTS,indent=2)+'\n')
    print(OUT)


if __name__=='__main__':main()
