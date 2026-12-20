import json
import pandas as pd
from project import ROOT, prepare

def test_saved_split_is_disjoint():
    manifest = pd.read_csv(ROOT / 'reports/split_manifest.csv')
    dev = manifest[manifest.split == 'dev']
    test = manifest[manifest.split == 'test']
    assert not set(dev.group) & set(test.group)
    assert not set(dev.fingerprint) & set(test.fingerprint)
    assert set(test.label).issubset(set(dev.label))

def test_selection_uses_cv():
    scores = pd.read_csv(ROOT / 'reports/cv_results.csv')
    result = json.loads((ROOT / 'reports/final_evaluation.json').read_text())
    assert result['selected_model'] == scores.loc[scores.cv_macro_f1.idxmax(), 'model']
    assert result['test_macro_f1'] > 0

def test_external_csv():
    df = prepare(pd.read_csv(ROOT / 'examples/new_jobs.csv'))
    assert len(df) == 2
