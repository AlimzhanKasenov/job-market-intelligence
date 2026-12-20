"""Interactive project showcase for the recorded defence."""
import re
import joblib
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from project import ROOT, SKILLS, prepare, clean

PROJECT_TITLE = 'Интеллектуальный анализ вакансий и требований рынка труда'
st.set_page_config(page_title=PROJECT_TITLE, page_icon='📊', layout='wide')
st.title(PROJECT_TITLE)
st.caption('Интерактивная демонстрация проекта машинного обучения')

MODEL_NAMES = {
    'dummy': 'Базовая модель',
    'lr_words': 'Логистическая регрессия · слова',
    'lr_bigrams': 'Логистическая регрессия · пары слов',
    'svm_words': 'Линейный SVM · слова',
    'svm_bigrams': 'Линейный SVM · пары слов',
    'svm_char': 'Линейный SVM · группы символов',
}

@st.cache_data
def load_dataset(path):
    return prepare(pd.read_csv(path))

@st.cache_resource
def load_model():
    return joblib.load(ROOT / 'models/selected.joblib')

@st.cache_resource
def search_index(texts):
    vec = TfidfVectorizer(max_features=50000)
    return vec, vec.fit_transform(texts)

@st.cache_data
def skill_counts(texts):
    series = pd.Series(texts)
    return {s: int(series.str.contains(r'(?i)(?<!\w)' + re.escape(s) + r'(?!\w)', regex=True).sum()) for s in SKILLS}

@st.cache_data
def cluster_sample(texts, k):
    sample = pd.Series(texts).sample(min(4000, len(texts)), random_state=42)
    if len(sample) < 10:
        raise ValueError('Для демонстрации кластеризации нужно минимум 10 вакансий.')
    vec = TfidfVectorizer(max_features=20000, min_df=2, ngram_range=(1, 2))
    matrix = vec.fit_transform(sample)
    dimensions = min(20, matrix.shape[0] - 1, matrix.shape[1] - 1)
    if dimensions < 2 or len(sample) < k:
        raise ValueError('Недостаточно текстовых признаков для кластеризации.')
    x = TruncatedSVD(n_components=dimensions, random_state=42).fit_transform(matrix)
    labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(x)
    return sample.index.to_numpy(), x, labels

def metric_row(df):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Вакансии', f'{len(df):,}')
    c2.metric('Категории', df.label.nunique() if 'label' in df else '—')
    groups = df.company.str.casefold().str.replace(r'[^\w]', '', regex=True)
    c3.metric('Компании после нормализации', groups.nunique())
    c4.metric('Средняя длина названия и описания', f"{df.text.str.len().mean():,.0f} симв.")

source = st.sidebar.radio('Раздел демонстрации', ['Главная', '1 · Данные', '2 · Предобработка', '3 · Навыки и поиск', '4 · Модели', '5 · Кластеры', '6 · Новая вакансия'])
uploaded = st.sidebar.file_uploader('Загрузить новый CSV', type='csv', help='Нужны столбцы title (или position) и description')
source_path = ROOT / 'data/research.csv'
try:
    df = prepare(pd.read_csv(uploaded)) if uploaded else load_dataset(source_path)
except Exception as exc:
    st.error(f'Не удалось прочитать данные: {exc}')
    st.stop()

if source == 'Главная':
    st.header('Пошаговая демонстрация')
    metric_row(df)
    st.markdown('Выберите раздел слева. Каждый раздел выполняет отдельный этап анализа и показывает результат.')
    st.info('Рекомендуемый порядок: Данные → Предобработка → Навыки и поиск → Модели → Кластеры → Новая вакансия.')
elif source == '1 · Данные':
    st.header('1. Данные и контроль качества')
    metric_row(df)
    st.subheader('График 1. Распределение категорий' if 'label' in df else 'График 1. Компании')
    st.bar_chart(df.label.value_counts().head(20) if 'label' in df else df.company.value_counts().head(20))
    st.subheader('Таблица 1. Примеры вакансий')
    cols = [c for c in ['title', 'company', 'label', 'date', 'url'] if c in df]
    st.dataframe(df[cols].head(50).rename(columns={'title': 'Название', 'company': 'Компания', 'label': 'Категория', 'date': 'Дата', 'url': 'Ссылка'}), width='stretch')
    if st.checkbox('Подготовить CSV к скачиванию'):
        st.download_button('Скачать очищенный CSV', df.to_csv(index=False).encode('utf-8-sig'), 'clean_jobs.csv')
elif source == '2 · Предобработка':
    st.header('2. Предобработка текста')
    if st.button('Показать пример очистки'):
        uploaded.seek(0) if uploaded else None
        raw = pd.read_csv(uploaded if uploaded else source_path)
        cleaned = df.description.iloc[0]
        matches = raw.description.fillna('').map(clean).eq(cleaned)
        original = str(raw.loc[matches, 'description'].iloc[0])
        st.text_area('Пример 1. До очистки', original[:3000], height=180)
        st.text_area('Пример 2. После очистки', cleaned[:3000], height=180)
        st.success(f'Длина текста: {len(original):,} → {len(cleaned):,} символов')
    st.write('Удаляются HTML-теги, нормализуются пробелы, обрабатываются пропуски, удаляются короткие и повторяющиеся описания.')
elif source == '3 · Навыки и поиск':
    st.header('3. Навыки и текстовый поиск')
    if st.button('Рассчитать частоты навыков'):
        counts = skill_counts(tuple(df.text))
        st.subheader('График 2. Частота упоминаний навыков')
        st.bar_chart(pd.Series(counts).sort_values(ascending=False))
    query = st.text_input('Запрос для поиска', 'python sql machine learning')
    if st.button('Найти похожие вакансии'):
        with st.spinner('Подготовка поискового индекса…'):
            vec, matrix = search_index(tuple(df.text))
        scores = cosine_similarity(vec.transform([query]), matrix).ravel()
        st.subheader('Таблица 2. Результаты поиска')
        st.dataframe(df.assign(similarity=scores).sort_values('similarity', ascending=False)[['title', 'company', 'similarity']].head(10).rename(columns={'title': 'Название', 'company': 'Компания', 'similarity': 'Сходство'}), width='stretch')
elif source == '4 · Модели':
    st.header('4. Сравнение ML-моделей')
    scores = pd.read_csv(ROOT / 'reports/cv_results.csv')
    scores = scores.assign(model=scores.model.map(MODEL_NAMES).fillna(scores.model))
    st.subheader('Таблица 3. Результаты моделей')
    st.dataframe(scores.rename(columns={'model': 'Модель', 'cv_macro_f1': 'Средний макро-F1', 'cv_std': 'Разброс', 'seconds': 'Время, с', 'folds': 'Результаты разбиений'}), width='stretch')
    st.subheader('График 3. Сравнение моделей по макро-F1')
    st.bar_chart(scores.set_index('model')['cv_macro_f1'])
    result = pd.read_json(ROOT / 'reports/final_evaluation.json', typ='series')
    st.subheader('Итоговая проверка')
    c1, c2, c3 = st.columns(3)
    c1.metric('Финальный macro-F1', f"{float(result['test_macro_f1']):.3f}")
    c2.metric('Точность', f"{float(result['test_accuracy']):.3f}")
    c3.metric('Пересечение компаний', str(result['company_overlap']))
    errors = pd.read_csv(ROOT / 'reports/holdout_predictions.csv')
    st.subheader('Таблица 4. Примеры ошибок')
    st.dataframe(errors[errors.label != errors.prediction].head(20).rename(columns={'title': 'Название', 'company': 'Компания', 'label': 'Исходная категория', 'prediction': 'Предсказание'}), width='stretch')
elif source == '5 · Кластеры':
    st.header('5. Кластеризация без учителя')
    k = st.slider('Количество кластеров', 3, 10, 6)
    if st.button('Запустить кластеризацию'):
        try:
            with st.spinner('Выполняется кластеризация…'):
                indices, x, labels = cluster_sample(tuple(df.text), k)
            sample = df.iloc[indices]
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
        st.subheader('График 4. Проекция кластеров')
        st.scatter_chart(pd.DataFrame({'Компонента 1': x[:, 0], 'Компонента 2': x[:, 1], 'Кластер': labels}), x='Компонента 1', y='Компонента 2', color='Кластер')
        if 'label' in sample:
            st.subheader('Таблица 5. Категории внутри кластеров')
            st.dataframe(sample.assign(cluster=labels).groupby('cluster').label.value_counts().groupby(level=0).head(5), width='stretch')
elif source == '6 · Новая вакансия':
    st.header('6. Проверка новой вакансии')
    text = st.text_area('Название и описание', 'We need a Python backend developer with Django, SQL and Linux experience to build REST services and automated tests.', height=180)
    if st.button('Запустить классификацию'):
        if len(text.strip()) < 40:
            st.error('Введите минимум 40 символов.')
        else:
            model = load_model()
            prediction = model.predict([text])[0]
            st.success(f'Предсказанная категория: {prediction}')
            margins = model.decision_function([text])[0]
            confidence = float(sorted(margins)[-1] - sorted(margins)[-2])
            st.metric('Относительная уверенность', f'{confidence:.2f}')
            if confidence < .15:
                st.warning('Описание близко к нескольким классам — нужна ручная проверка.')
