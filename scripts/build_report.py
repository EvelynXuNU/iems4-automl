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
    if height>647: raise ValueError(f'Page overflows: {title}: {height:.1f} points')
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

    page('Assignment 4 - Tuning batch size and activation with GA and BO',[
        p(f'GitHub username: <b>{repository["username"]}</b>. {repo_line}'),
        p('I compared a genetic algorithm (GA) and Bayesian optimization (BO) for classifying handwritten digits. Both methods tune batch size and hidden activation using validation macro-F1. The supplied Assignment 3 files store FEMNIST client records, rather than the four arrays named in the assignment. The training file contains 31,825 images with 62 labels. Following LEAF\'s label mapping, I kept labels 0-9: 9,517 digit images from 100 clients.'),
        p('I used one stratified image-level split, with seed 2026: 7,613 training images and 1,904 validation images. The test file was first opened during final evaluation, after all settings and selections had been frozen. The 28 x 28 images already have values in [0,1]. I applied the fixed transform 1-x so ink has positive values; this requires no fitted preprocessing.'),
        table([['Fixed component','Value / policy'],
            ['Architecture','784 inputs, 64 hidden units, 10 softmax outputs'],
            ['Training','Cross-entropy; mini-batch SGD; learning rate 0.05'],
            ['Optimizer settings','Momentum 0.9, no Nesterov momentum, alpha 0'],
            ['Search space','Every integer B from 16 to 1024; ReLU, sigmoid, tanh'],
            ['Shared randomness','Training seed 17; search seeds 1, 2, 3'],
            ['Study and selection','30 evaluations per method per seed; select seed 1'],
            ['Final retraining','Fresh models; all 9,517 examples; seed 101']], [142,326]),
        p('Macro-F1 gives equal weight to all ten digits. Undefined per-class F1 values count as zero, so a model that never predicts a digit is still penalized for that class. Each new configuration starts from fresh weights. I used scikit-learn for the neural network and wrote the GA with NumPy, without a specialized GA package.'),
        p('Checking exact image hashes found 20 extra copies and no duplicate group with conflicting labels. Six validation images match training images. I kept the original split and also calculated validation F1 on the remaining 1,898 images. Page 7 examines a separate concern: whether sharing writers between training and validation makes the task easier.')])

    page('1. Genetic Algorithm: method and results',[
        p('I encoded each candidate as [B, activation] and sampled ten distinct initial candidates uniformly. Roulette selection draws two parents with replacement, with probability proportional to validation F1. One-point crossover cuts between the two genes and exchanges the activations; one child is chosen at random. Each gene then mutates independently with probability 0.25, drawing from its full allowed domain, including its current value.'),
        p(f'Each generation adds five children. Existing members age by one, and the five oldest are removed; earlier birth ID breaks age ties. Children start at age zero. This rule can remove the best model. If all fitnesses are zero, parent selection is uniform; invalid fitness stops the run. In seed 1, parent probabilities ranged from {min(parent_probabilities):.4f} to {max(parent_probabilities):.4f}. Since these are close to 0.1, roulette selection barely favors the better models here.'),
        figure('ga_population',2.8),
        p('Figure 1. Population mean and maximum validation F1 in the seed-1 run. Generation 0 is the initial population. The maximum can fall when aging removes a strong individual.'),
        p(f'Following the assignment, I selected the best member of the last generation: <b>B={ga["winner"]["batch_size"]}, {act(ga["winner"])}</b>, with validation macro-F1 <b>{f(ga["winner_fitness"])}</b>. The best score seen earlier was {f(ga["historical_best"])}. The drop is a consequence of age-based replacement, rather than a reason to substitute the earlier model.'),
        p('I rejected previously evaluated chromosomes so each evaluation adds a new configuration. After 100 duplicate proposals for one child, the code draws an unseen chromosome uniformly and logs a restart; none occurred in the main runs. This policy also prevents retired strong models from returning, so it can worsen the last-generation result. Populations stay fixed in size. A budget ending mid-generation is recorded explicitly; all main runs finished complete generations.')])

    progress=[['Trial','B','Activation','Validation macro-F1']]
    progress += [[t['evaluation'],t['candidate']['batch_size'],act(t['candidate']),f"{t['fitness']:.5f}"] for t in bo['trials']]
    # Compact table uses full 12-point text and leading; no type reduction.
    progress_table=table(progress,[48,70,110,240])
    progress_table.setStyle(TableStyle([('TOPPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),0)]))
    page('2. Bayesian Optimization: method and seed-1 progress',[
        p('I used the assigned BayesianOptimization package, version 3.1.0. Batch size is an integer parameter and activation uses one-hot encoding. Six distinct random evaluations initialize a Matern-2.5 Gaussian process. The kernel has separate length scales for each input; expected improvement uses xi=0.005, with alpha=0.000001 and normalized targets. This encoding gives activations no artificial numeric order.'),
        progress_table,
        p(f'Final choice: <b>B={bo["winner"]["batch_size"]}, {act(bo["winner"])}</b>, validation macro-F1 <b>{f(bo["winner_fitness"])}</b>. The table shows all 30 evaluations. The unedited package progress output, with extra precision and a repeated final checkpoint line, is saved in evidence/main/bo_seed1/progress.log.')])

    ablations=[['Population / children','Mutation','Final regret','Historical regret']]
    for setting in [(6,3,0),(6,3,.05),(6,3,.25),(6,3,1),(6,6,.25),(10,2,.25)]:
        rows=[r for r in ops['records'] if (r['population'],r['offspring'],r['mutation'])==setting]
        ablations.append([f'{setting[0]} / {setting[1]}',setting[2],f(sum(r['selected_regret'] for r in rows)/30),f(sum(r['historical_regret'] for r in rows)/30)])
    page('GA validation: inheritance, aging, and mutation',[
        figure('ga_genealogy',3.1),
        p('Figure 2. My GA genealogy plot links parents to children and tracks which models remain in each generation. Color gives validation F1; dot area gives age. Strong early models disappear as their generation ages out. Together with Figure 1, this explains why the last winner scores below the historical best.'),
        p(f'To check that survival depends on age, I assigned five fitness values to fixed ages in all {ops["age_fitness_permutations"]} possible orders. The oldest was removed every time, even when it was the best. Separately, 100,000 parent draws differed from the expected roulette probabilities by at most {mechanics["maximum_probability_error"]:.5f}; for all-zero fitness, the maximum error from uniform selection was {mechanics["zero_fitness_maximum_error"]:.5f}.'),
        table(ablations,[150,75,120,123]),
        p('I then varied mutation and replacement on a known 48-point objective: f=max(0, 1-0.004(B-23)^2-c), with c=0.13 for ReLU, 0.25 for sigmoid, and 0 for tanh. Each row averages 30 search seeds and 30 evaluations per seed. Regret is 1 minus fitness. With population 6 / children 3, increasing mutation from 0 to 1 reduced final regret from 0.0665 to 0.0433. Replacing only 2 of 10 members gave 0.0194. Low historical regret alongside larger final regret shows that finding good models and retaining them are different problems. These tests did not change the main settings.')])

    ref=[['Search','Synthetic regret','ML regret (B=16-18)']]
    restricted=ml['restricted_ml_oracle']
    for method in ['ga','bo','random']:
        values=[r['regret'] for r in restricted['records'] if r['method']==method]
        ref.append([method.upper(),f(synth['aggregate'][method]['mean_regret']),f(sum(values)/len(values))])
    bo_row=next(r for r in study['records'] if r['method']=='bo' and r['search_seed']==1)
    page('BO validation: search coverage and known optima',[
        figure('bo_atlas',3.8),
        p('Figure 3. My BO search map shows sampled batch sizes and activations, colored by validation F1. Numbers mark trials that improved the best score. The lower panel shows score against trial number. The winner appeared at trial 5, during random initialization; none of the 24 BO-guided trials improved it. This run alone gives no evidence that the acquisition rule helped.'),
        table(ref,[100,175,193]),
        p('For a correctness check with a known answer, I evaluated all 48 synthetic points, then gave each search 18 evaluations. BO found the optimum in all three seeds. I also trained all nine models at B=16,17,18 with the three activations, then allowed six search evaluations. BO and random search found that optimum 3/3 times; GA did so 1/3. The table gives mean regret across seeds. These small references check recovery, but do not establish full-range search quality.'),
        p(f'For boundary and failure cases, an exhaustive six-point test covered both batch endpoints and all activations. A flat objective still produced ten distinct evaluations. Duplicate suggestions are retried ten times, then replaced by an unseen random point. Seed 1 recorded {bo_row["duplicates"]} duplicate suggestions and {bo_row["fallbacks"]} fallbacks. Integer and one-hot kernel transforms preserve the mixed domain. Failed or capped training is rejected instead of being supplied to BO as a converged score.')])

    conv=[['Configuration','Epochs','Base F1','Doubled F1','Change']]
    for r in ml['convergence']['probes']:
        conv.append([f'{r["candidate"]["batch_size"]} / {act(r["candidate"])}',r['base_epochs'],f(r['base_f1']),f(r['extended_f1']),f(r['f1_change'])])
    for r in selected:
        conv.append([f'{r["method"].upper()} selected',r['epochs'],f(r['base_f1']),f(r['extended_f1']),f(r['f1_change'])])
    page('Checking the shared model: stopping, fitting, and leakage',[
        p('Both searches use the same stopping rule, based on full-training cross-entropy. After at least 100 epochs, I compare the mean losses of two consecutive 25-epoch windows. Their absolute difference must be at most t=0.0005+0.002*abs(previous mean), and the recent loss range must be at most 2t. Both conditions must hold for five consecutive checks. Fitness is validation macro-F1 at that epoch.'),
        p('An earlier, looser rule failed the B=1024/sigmoid longer-training check, so I revised it before the main study. A run reaching the 4,000-epoch cap is rejected. Pilot and capped integration runs are excluded from the results. Across partial_fit calls, the code preserves the shuffle generator and SGD momentum. Scikit-learn\'s activation-specific initialization scaling is retained. Cached scores are tied to data, settings, seed, library versions, and training-code checksum.'),
        table(conv,[140,55,88,100,85]),
        p('To challenge premature stopping, I trained the three probes and both selected candidates for twice their stopping durations, starting from the same seeds. All five histories exactly matched the original runs up to stopping. F1 changes were below the predeclared 0.01 threshold, and the three probe rankings stayed unchanged (Spearman correlation 1). However, loss continued to fall and tanh gained 0.0032 F1. The rule is a practical stopping criterion; it cannot resolve every small difference between configurations.'),
        p('To check whether the model could fit a simple case, I used 12 images per digit, B=32/ReLU, and 400 epochs. Training macro-F1 reached 1.0000, above the diagnostic target 0.98. This supports the training and label alignment, without saying how well the model generalizes.'),
        p(f'To check for suspicious validation performance, I shuffled training labels and kept validation labels unchanged. After 150 epochs at B=128/ReLU, training F1 was {f(ml["shuffled_labels"]["train_f1"])} and validation F1 was {f(ml["shuffled_labels"]["validation_f1"])}. A 500-permutation chance reference had mean {f(ml["shuffled_labels"]["null_mean"])} and 99th percentile {f(ml["shuffled_labels"]["null_99th_percentile"])}. The observed validation score was consistent with chance. This is reassuring, but does not rule out every form of leakage.'),
        p('These experiments test the evaluator used by both GA and BO. Separately, 21 regression tests cover the search operators, deterministic training, invalid candidates, cache separation, resumed SGD, and final-evaluation guards. Those software checks support the experiments above; passing them alone would not show that the search works.')])

    seeds=[['Probe','Seed 1','Seed 2','Seed 3','Range']]
    for b,a in [(16,'relu'),(128,'tanh'),(1024,'sigmoid')]:
        scores=[r['validation_f1'] for r in ml['training_seed_sensitivity']['records'] if r['candidate']=={'batch_size':b,'activation':a}]
        seeds.append([f'{b} / {act({"activation":a})}',*[f(v) for v in scores],f(max(scores)-min(scores))])
    writer=ml['writer_disjoint']
    page('Sensitivity to batch size, training seed, and writer split',[
        figure('grid',2.5),
        p('Figure 4. I trained all three activations at seven batch sizes, using the same split, seed, and stopping rule as the searches. The strongest measured point, B=16/ReLU, scored 0.9733, above both selected models. This exposes a weakness of the 30-evaluation searches. The grid covers 21 of 3,027 possible configurations; it is not a complete reference, and I did not substitute its best point for either search result.'),
        table(seeds,[140,82,82,82,82]),
        p('I repeated three fixed configurations with training seeds 1, 2, and 3. All nine runs converged. The ranges above show that changing training randomness alone can move F1 by several thousandths. The main searches all use seed 17, so their small score differences should not be read as a reliable ordering across training seeds.'),
        p(f'I also held out 20% of writers, using split seed 2026. This produced {writer["group_train_examples"]} training images and {writer["group_validation_examples"]} validation images, with no shared writer. For B=128/ReLU, F1 fell from {f(writer["pooled_validation_f1"])} on the pooled split to {f(writer["group_validation"]["macro_f1"])}. Per-digit F1 ranged from {min(writer["group_validation"]["per_class_f1"]):.4f} to {max(writer["group_validation"]["per_class_f1"]):.4f}. This suggests the pooled split is easier, although changed sample counts and composition mean the drop cannot be attributed only to new writers.'),
        p('Finally, I recalculated selected-model validation scores after excluding the six exact training matches; both scores appear on page 8. Their small changes do not address near-duplicate handwriting or shared writers. Hashing checks exact equality only, which is why the writer-split experiment is also needed.')])

    study_rows=[['Method / seed','B','Act.','F1','Clean F1','Epochs']]
    for r in study['records']:
        study_rows.append([f'{r["method"].upper()} / {r["search_seed"]}',r['candidate']['batch_size'],act(r['candidate']),f(r['validation_f1']),f(r['clean_validation_f1']),r['epochs']])
    aggregates=study['aggregate']
    page('Comparing GA, BO, and random search across seeds',[
        figure('repeated_search',2.7),
        p('Figure 5. Mean best-observed F1 across three search seeds; bands show the smallest and largest values. GA crosses mark last-generation selections. Each run has 30 distinct converged evaluations with the same data and training settings.'),
        table(study_rows,[110,45,70,80,85,78]),
        p('Mean selected F1 (sample SD across search seeds): '+ '; '.join(f'{m.upper()} {aggregates[m]["mean"]:.4f} ({aggregates[m]["sample_sd"]:.4f})' for m in ['ga','bo','random'])+'. BO has the highest mean here, but the differences are small and three seeds are insufficient to establish superiority. Clean F1 excludes the six validation images that match training images.'),
        p(f'Both seed-1 choices use ReLU, but GA selects B={ga["winner"]["batch_size"]} and BO B={bo["winner"]["batch_size"]}. GA needs no smooth surrogate and its fitness evaluations can run in parallel; its disadvantages here are weak roulette pressure and losing strong models through aging. BO uses earlier scores to guide proposals, but depends on the kernel and acquisition settings. Random search remains competitive. The budgets match evaluation counts, not compute: training durations vary, and shared caches and concurrent runs prevent a fair speed comparison.')])

    final_rows=[['Method','B / activation','Epochs','Test macro-F1']]
    for m,r in finals.items(): final_rows.append([m.upper(),f'{r["candidate"]["batch_size"]} / {act(r["candidate"])}',r['epochs'],f"{r['test']['macro_f1']:.5f}"])
    unmatched={m:(f"{r['test_without_exact_training_matches']['macro_f1']:.5f}"
                  if r['test_without_exact_training_matches'] is not None else 'undefined')
               for m,r in finals.items()}
    page('Final retraining and held-out test results',[
        p(f'I froze all decisions before opening the test file (manifest hash begins {manifest["decision_hash"][:16]}). Search seed 1 supplies both selections; seeds 2 and 3 only measure search variability. I trained fresh models with seed 101 on all 9,517 training-plus-validation images. Before test access, I fixed each duration to the number of epochs used by its selected convergence run, now with a full pass over the combined data per epoch.'),
        figure('final_training',3),
        p('Figure 6. Training macro-F1 at every combined-data epoch. GA used 429 epochs and BO 117. These durations were fixed in advance; I did not re-estimate convergence on the larger dataset or choose a checkpoint using test performance.'),
        table(final_rows,[65,190,75,138]),
        p(f'The test file contains {finals["ga"]["test_examples"]} digit images. I saved the model weights, predictions, per-digit F1, and confusion matrices. A separate checking script recomputed the reported metrics from the saved predictions. Each method was evaluated once; running the same final command again reuses the saved result. No settings or selections changed after test evaluation.'),
        p(f'The planned post-freeze overlap check found {finals["ga"]["test_examples_with_exact_training_match"]} test images identical to combined-training images. Removing those examples only for reporting gives F1 of {unmatched["ga"]} for GA and {unmatched["bo"]} for BO. The primary scores above include all test digits. Their difference is {abs(finals["ga"]["test"]["macro_f1"]-finals["bo"]["test"]["macro_f1"]):.6f}, too small to support a useful claim that either method is better on the basis of this test set and one final training seed.')])

    page('Running the experiments and what I would do next',[
        p('From the repository root, create and activate a Python virtual environment as described in README. Place the supplied train_data.npy and test_data.npy in Assignment3-data/; course images are excluded from the repository. I used Python 3.9.6, NumPy 2.0.2, scikit-learn 1.6.1, SciPy 1.13.1, and bayesian-optimization 3.1.0. The exact versions are in requirements-lock.txt.'),
        code('python -m pip install -r requirements-lock.txt\npython -m pip install -e . --no-deps\npython -m automl.cli prepare\npython -m pytest -q'),
        p('The all suite checks selection mechanics, known-optimum recovery, and the model experiments on pages 4-7. The operators command runs 120 age/fitness assignments and 180 GA comparisons; grid trains the 21 batch/activation probes. The study repeats the three searches. The winners and replay commands check longer training and exact history reproduction; summary verifies the saved trials and selections.'),
        code('python -m automl.cli validate --suite all \\\n  --out runs/evidence --config configs/main.json\npython -m scripts.extra_validation operators\npython -m scripts.extra_validation grid\npython scripts/run_study.py\npython -m scripts.extra_validation winners\npython -m scripts.extra_validation replay \\\n  --ml-evidence runs/evidence/validation/ml\npython -m scripts.extra_validation summary'),
        p('Review validation before freezing and evaluating. Published results and logs are in evidence/; a fresh run writes runs/. README explains each experiment, and scripts/ contains the checking and plotting code.'),
        code('python -m automl.cli freeze \\\n  runs/main/ga_seed1/result.json \\\n  runs/main/bo_seed1/result.json --out runs/main\npython -m automl.cli final'),
        p('<b>With three more months,</b> I would spend the first month repeating the comparison across more training and search seeds, with nested writer-aware splits to estimate selection bias. In month two, I would evaluate a denser batch grid and longer training, then compare budgets measured in updates, epochs, and compute. I would also test whether allowing retired GA chromosomes to return or changing the BO kernel improves search. In month three, I would investigate near-duplicates and errors on unseen writers. Any new choices would be assessed on a fresh held-out dataset, since this test set has already been used.'),
        p('The practical stopping rule, three search seeds, one primary split, and one final training seed limit the comparison. Exact-image checks also miss near-duplicates. These results do not establish a general ranking of GA and BO.')])

    doc=BaseDocTemplate(str(OUT),pagesize=letter,rightMargin=72,leftMargin=72,
                         topMargin=72,bottomMargin=72,title='Assignment 4 - AutoML',
                         author=repository['username'])
    frame=Frame(72,72,468,648,leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)
    doc.addPageTemplates(PageTemplate(id='report',frames=[frame]))
    doc.build(STORY)
    (ROOT/'reports/page_layout.json').write_text(json.dumps(PAGE_HEIGHTS,indent=2)+'\n')
    print(OUT)


if __name__=='__main__':main()
