"""Reproducible job-market research and inference."""
import argparse
import html
import json
import re
from pathlib import Path
import joblib
import pandas as pd
import requests
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, f1_score, accuracy_score

ROOT = Path(__file__).resolve().parent
SKILLS = ['python', 'sql', 'java', 'javascript', 'typescript', 'react', 'docker', 'kubernetes', 'aws', 'pytorch', 'tensorflow', 'excel', 'git', 'linux']

def clean(value):
    return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', str(value)))).strip()

def prepare(df):
    df = df.copy()
    if 'title' not in df and 'position' in df:
        df = df.rename(columns={'position': 'title'})
    if df.columns.duplicated().any():
        raise ValueError('Названия столбцов должны быть уникальными.')
    if not {'title', 'description'}.issubset(df.columns):
        raise ValueError('Обязательные столбцы: title (или position), description.')
    for col in ['title', 'description']:
        df[col] = df[col].fillna('').map(clean)
    df = df[df.description.str.len().ge(40) & df.title.str.len().gt(0)]
    df = df[df.description.str.contains(r'[^\W\d_]{2,}', regex=True)]
    df = df.drop_duplicates('description').reset_index(drop=True)
    if df.empty:
        raise ValueError('Нет пригодных описаний: необходимо минимум 40 символов.')
    if 'company' not in df:
        df['company'] = 'unknown'
    df['company'] = df.company.fillna('unknown').astype(str)
    df['text'] = df.title + ' ' + df.description
    return df

def fetch():
    response = requests.get('https://remoteok.com/api', timeout=60, headers={'User-Agent': 'JobMarketResearch/1.0'})
    response.raise_for_status()
    payload = response.json()
    folder = ROOT / 'data'
    folder.mkdir(exist_ok=True)
    (folder / 'source.json').write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
    df = prepare(pd.DataFrame([r for r in payload if 'position' in r]))
    # The target is a publisher-provided tag, never inferred from job titles.
    df['label'] = df.tags.map(lambda x: x[0] if isinstance(x, list) and x else '')
    df.to_csv(folder / 'jobs.csv', index=False)
    return df

def train(df):
    if 'label' not in df:
        raise ValueError('Для обучения нужен столбец label с независимой разметкой.')
    df = df[df.label.notna() & df.label.ne('')].copy()
    counts = df.label.value_counts()
    df = df[df.label.isin(counts[counts >= 5].index)]
    if df.label.nunique() < 2 or df.company.nunique() < 5:
        raise ValueError('Нужно минимум два класса по 5 примеров и 5 компаний.')
    train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=42).split(df, groups=df.company))
    tr, te = df.iloc[train_idx], df.iloc[test_idx]
    if tr.label.nunique() < 2:
        raise ValueError('В train недостаточно классов после разделения по компаниям.')
    configs = [('dummy', DummyClassifier(strategy='most_frequent'), (1, 1)), ('tfidf_logreg', LogisticRegression(max_iter=1500, class_weight='balanced'), (1, 1)), ('tfidf_svm_bigrams', LinearSVC(class_weight='balanced'), (1, 2))]
    results = []
    (ROOT / 'models').mkdir(exist_ok=True)
    (ROOT / 'reports').mkdir(exist_ok=True)
    for name, estimator, ngrams in configs:
        model = make_pipeline(TfidfVectorizer(max_features=30000, sublinear_tf=True, ngram_range=ngrams), estimator)
        model.fit(tr.text, tr.label)
        pred = model.predict(te.text)
        results.append({'model': name, 'macro_f1': f1_score(te.label, pred, average='macro', zero_division=0), 'accuracy': accuracy_score(te.label, pred)})
        (ROOT / 'reports' / f'{name}.json').write_text(json.dumps(classification_report(te.label, pred, output_dict=True, zero_division=0), indent=2), encoding='utf-8')
        joblib.dump(model, ROOT / 'models' / f'{name}.joblib')
    pd.DataFrame(results).to_csv(ROOT / 'reports/metrics.csv', index=False)
    split = {'train_rows': len(tr), 'test_rows': len(te), 'company_overlap': len(set(tr.company) & set(te.company)), 'train_classes': tr.label.value_counts().to_dict(), 'test_classes': te.label.value_counts().to_dict(), 'seed': 42}
    (ROOT / 'reports/split.json').write_text(json.dumps(split, indent=2), encoding='utf-8')
    te.assign(prediction=model.predict(te.text)).to_csv(ROOT / 'reports/test_predictions.csv', index=False)
    return pd.DataFrame(results)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['fetch', 'train'])
    args = parser.parse_args()
    if args.command == 'fetch':
        print(f'Collected {len(fetch())} jobs')
    else:
        print(train(prepare(pd.read_csv(ROOT / 'data/jobs.csv'))).to_string(index=False))
