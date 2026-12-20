import json
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, f1_score
from streamlit.testing.v1 import AppTest
from project import ROOT


def test_report_metrics_and_groups():
    predictions = pd.read_csv(ROOT / 'reports/holdout_predictions.csv')
    manifest = pd.read_csv(ROOT / 'reports/split_manifest.csv')
    result = json.loads((ROOT / 'reports/final_evaluation.json').read_text())
    assert abs(accuracy_score(predictions.label, predictions.prediction) - result['test_accuracy']) < 1e-10
    assert abs(f1_score(predictions.label, predictions.prediction, labels=sorted(manifest.label.unique()), average='macro', zero_division=0) - result['test_macro_f1']) < 1e-10
    assert not set(manifest[manifest.split == 'dev'].group) & set(manifest[manifest.split == 'test'].group)


def test_frontend_actions():
    app = AppTest.from_file('frontend.py', default_timeout=90).run()
    assert not app.exception
    for section in ['1 · Данные', '2 · Предобработка', '3 · Навыки и поиск', '4 · Модели', '5 · Кластеры', '6 · Новая вакансия']:
        app.sidebar.radio[0].set_value(section).run()
        assert not app.exception, section
        if section.startswith(('2', '3', '5', '6')):
            app.button[0].click().run()
            assert not app.exception, section
        if section.startswith('3'):
            app.button[1].click().run()
            assert not app.exception


def test_saved_model_inference():
    model = joblib.load(ROOT / 'models/selected.joblib')
    prediction = model.predict(['Python developer building Django services with PostgreSQL and automated tests.'])
    assert prediction[0] in model.classes_
