"""Pinned corpus, company-disjoint CV and untouched final holdout."""
import hashlib
import json
import time
import argparse
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import joblib
import sklearn
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from project import ROOT, prepare

REV = 'b56a6054c10f1266a141e37c8df66c79ff2863af'
URL = f'https://huggingface.co/datasets/lang-uk/recruitment-dataset-job-descriptions-english/resolve/{REV}/data/train-00000-of-00001.parquet'

def collect():
    folder = ROOT / 'data'
    folder.mkdir(exist_ok=True)
    path = folder / 'corpus.parquet'
    if not path.exists():
        with requests.get(URL, stream=True, timeout=120) as response:
            response.raise_for_status()
            with path.with_suffix('.part').open('wb') as stream:
                for chunk in response.iter_content(1024 * 1024):
                    stream.write(chunk)
        path.with_suffix('.part').replace(path)
    raw = pd.read_parquet(path)
    df = prepare(raw.rename(columns={'Position': 'title', 'Long Description': 'description', 'Company Name': 'company', 'Primary Keyword': 'label', 'Published': 'date'}))
    df = df[df.label.notna() & df.company.ne('unknown')].copy()
    df['group'] = df.company.str.casefold().str.replace(r'[^\w]', '', regex=True)
    df = df[df.group.str.len() > 0]
    # Remove lightly reformatted descriptions before any split.
    df['fingerprint'] = df.description.str.casefold().str.replace(r'\W+', '', regex=True).map(lambda x: hashlib.sha256(x.encode()).hexdigest())
    df = df.drop_duplicates('fingerprint')
    # Fixed bounded research sample: reproducible on ordinary laptops.
    df = df.groupby('label', group_keys=False).sample(frac=1, random_state=42).groupby('label').head(600)
    counts = df.label.value_counts()
    df = df[df.label.isin(counts[counts >= 100].index)].reset_index(drop=True)
    df.to_csv(folder / 'research.csv', index=False)
    report = {'source': URL, 'revision': REV, 'license': 'MIT (dataset card)', 'raw_rows': len(raw), 'research_rows': len(df), 'classes': df.label.value_counts().to_dict(), 'companies': df.group.nunique(), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'sampling': 'up to 600 rows per class, seed 42; classes >=100; not representative prevalence'}
    (ROOT / 'reports').mkdir(exist_ok=True)
    (ROOT / 'reports/data.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False), flush=True)

def run():
    df = pd.read_csv(ROOT / 'data/research.csv').fillna('')
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=2026).split(df, groups=df.group))
    dev, test = df.iloc[a], df.iloc[b]
    splits = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42).split(dev, dev.label, dev.group))
    configs = [('dummy', DummyClassifier(strategy='most_frequent'), 'word', (1, 1)), ('lr_words', LogisticRegression(max_iter=1000, class_weight='balanced'), 'word', (1, 1)), ('lr_bigrams', LogisticRegression(max_iter=1000, class_weight='balanced'), 'word', (1, 2)), ('svm_words', LinearSVC(class_weight='balanced'), 'word', (1, 1)), ('svm_bigrams', LinearSVC(class_weight='balanced'), 'word', (1, 2)), ('svm_char', LinearSVC(class_weight='balanced'), 'char_wb', (3, 5))]
    rows, models = [], {}
    for name, clf, analyzer, grams in configs:
        start = time.perf_counter()
        model = make_pipeline(TfidfVectorizer(max_features=50000, min_df=2, sublinear_tf=True, analyzer=analyzer, ngram_range=grams), clf)
        scores = cross_val_score(model, dev.text, dev.label, cv=splits, scoring='f1_macro', n_jobs=1)
        row = {'model': name, 'cv_macro_f1': scores.mean(), 'cv_std': scores.std(), 'seconds': time.perf_counter()-start, 'folds': scores.tolist()}
        rows.append(row)
        models[name] = model
        print(row, flush=True)
    winner = max(rows, key=lambda x: x['cv_macro_f1'])['model']
    model = models[winner].fit(dev.text, dev.label)
    pred = model.predict(test.text)
    labels = sorted(set(df.label))
    # Resample companies, not dependent individual rows.
    rng = np.random.default_rng(42)
    groups = test.group.unique()
    indices = {g: np.flatnonzero(test.group.to_numpy() == g) for g in groups}
    bootstrap = []
    for _ in range(300):
        idx = np.concatenate([indices[g] for g in rng.choice(groups, len(groups), replace=True)])
        bootstrap.append(f1_score(test.label.iloc[idx], pred[idx], labels=labels, average='macro', zero_division=0))
    summary = {'selected_model': winner, 'test_macro_f1': f1_score(test.label, pred, labels=labels, average='macro', zero_division=0), 'test_accuracy': accuracy_score(test.label, pred), 'company_bootstrap_95_interval': np.quantile(bootstrap, [.025, .975]).tolist(), 'dev_rows': len(dev), 'test_rows': len(test), 'company_overlap': len(set(dev.group) & set(test.group)), 'fingerprint_overlap': len(set(dev.fingerprint) & set(test.fingerprint)), 'python': platform.python_version(), 'sklearn': sklearn.__version__, 'selection': '3-fold company-disjoint CV on dev only; holdout seed 2026'}
    reports = ROOT / 'reports'
    pd.DataFrame(rows).to_csv(reports / 'cv_results.csv', index=False)
    (reports / 'final_evaluation.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    pd.DataFrame(classification_report(test.label, pred, output_dict=True, zero_division=0)).T.to_csv(reports / 'per_class.csv')
    pd.DataFrame(confusion_matrix(test.label, pred, labels=labels), index=labels, columns=labels).to_csv(reports / 'confusion_matrix.csv')
    test[['title', 'company', 'label']].assign(prediction=pred).to_csv(reports / 'holdout_predictions.csv', index=False)
    df[['fingerprint', 'group', 'label']].assign(split=np.where(df.index.isin(b), 'test', 'dev')).to_csv(reports / 'split_manifest.csv', index=False)
    (ROOT / 'models').mkdir(exist_ok=True)
    joblib.dump(model, ROOT / 'models/selected.joblib')
    # Unsupervised experiment: discover broad vacancy profiles without using labels.
    sample = df.sample(min(6000, len(df)), random_state=42)
    cluster_pipe = make_pipeline(TfidfVectorizer(max_features=30000, min_df=3, sublinear_tf=True, ngram_range=(1, 2)), TruncatedSVD(n_components=30, random_state=42))
    embedding = cluster_pipe.fit_transform(sample.text)
    cluster_rows = []
    for k in [4, 6, 8]:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels_k = km.fit_predict(embedding)
        cluster_rows.append({'k': k, 'silhouette': silhouette_score(embedding, labels_k), 'inertia': km.inertia_})
    best_k = max(cluster_rows, key=lambda x: x['silhouette'])['k']
    km = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit(embedding)
    sample.assign(cluster=km.labels_).groupby('cluster').label.value_counts().groupby(level=0).head(5).to_csv(reports / 'cluster_profiles.csv')
    pd.DataFrame(cluster_rows).to_csv(reports / 'clustering.csv', index=False)
    if 'date' in df:
        years = pd.to_datetime(df.date, errors='coerce', utc=True).dt.year
        df.assign(year=years).dropna(subset=['year']).groupby(['year', 'label']).size().reset_index(name='vacancies').to_csv(reports / 'category_trends.csv', index=False)
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['collect', 'train'])
    args = parser.parse_args()
    collect() if args.command == 'collect' else run()
