"""Generate a concise report from measured results, never invented scores."""
import json
import pandas as pd
from project import ROOT

def main():
    r = ROOT / 'reports'
    scores = pd.read_csv(r / 'cv_results.csv').set_index('model')
    result = json.loads((r / 'final_evaluation.json').read_text())
    errors = pd.read_csv(r / 'holdout_predictions.csv')
    wrong = errors[errors.label != errors.prediction]
    pairs = wrong.groupby(['label', 'prediction']).size().sort_values(ascending=False).head(12)
    lines = ['# Результаты исследования', '', f"Выбрана модель: {result['selected_model']}.", f"Финальный macro-F1: {result['test_macro_f1']:.4f}; accuracy: {result['test_accuracy']:.4f}.", f"95% bootstrap-интервал macro-F1 по компаниям: {result['company_bootstrap_95_interval']}.", f"Dev: {result['dev_rows']}; test: {result['test_rows']}. Пересечение компаний: {result['company_overlap']}.", '', '## Проверенные гипотезы', '']
    for family in ['lr', 'svm']:
        delta = scores.loc[f'{family}_bigrams', 'cv_macro_f1'] - scores.loc[f'{family}_words', 'cv_macro_f1']
        lines.append(f'- {family}: изменение CV macro-F1 при добавлении биграмм: {delta:+.4f}. Это наблюдение на трёх разбиениях, не доказательство статистической значимости.')
    lines += ['', '## Частые ошибки', '']
    for (actual, predicted), count in pairs.items():
        lines.append(f'- {actual} → {predicted}: {count} случаев.')
    lines += ['', 'Категории пересекаются по смыслу: например, язык программирования может соседствовать с ролью. Ошибки требуют анализа текста и разметки. Высокая оценка на историческом корпусе не гарантирует перенос на свежие вакансии. Дальнейший эксперимент — независимая ручная разметка нового периода.', '', 'Синтетические строки examples/new_jobs.csv предназначены только для проверки интерфейса и не участвуют в измерении качества.']
    (r / 'RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')

if __name__ == '__main__':
    main()
