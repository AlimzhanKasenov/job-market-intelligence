import re
import json
import joblib
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from project import ROOT, SKILLS, prepare

@st.cache_resource
def search_index(texts):
    vectorizer = TfidfVectorizer(max_features=50000)
    return vectorizer, vectorizer.fit_transform(texts)

st.set_page_config(page_title='Интеллектуальный анализ вакансий и требований рынка труда', layout='wide')
st.title('Интеллектуальный анализ вакансий и требований рынка труда')
st.caption('Исследование IT-вакансий: категории, навыки, текстовый поиск. Интерфейс работает локально.')
st.link_button('Обучающий корпус: lang-uk', 'https://huggingface.co/datasets/lang-uk/recruitment-dataset-job-descriptions-english')
st.link_button('Источник: Remote OK', 'https://remoteok.com')
source = st.selectbox('Выборка для анализа', ['Исследовательский корпус', 'Свежие вакансии Remote OK'])
upload = st.file_uploader('CSV: title, description; дополнительно company, url, label', type='csv')
try:
    local = ROOT / ('data/research.csv' if source == 'Исследовательский корпус' else 'data/jobs.csv')
    raw = pd.read_csv(upload if upload else local)
    df = prepare(raw)
except (ValueError, OSError, pd.errors.ParserError) as exc:
    st.error(str(exc))
    st.stop()
st.metric('Уникальные пригодные вакансии', len(df))
st.caption(f'Входных строк: {len(raw)}; исключено пустых, коротких или повторных: {len(raw) - len(df)}.')
tabs = st.tabs(['Демонстрация', 'Обзор', 'Навыки и поиск', 'Модели', 'Структура рынка', 'Новая вакансия'])
with tabs[0]:
    st.header('Практическая демонстрация проекта')
    st.caption('Пункты идут в порядке записи защиты. Текст можно читать по экрану.')
    with st.expander('1. Цель проекта', expanded=True):
        st.markdown('''**Что показать:** главную страницу и число вакансий.\n\n**Что сказать:** «Цель проекта — автоматически анализировать рынок IT-вакансий и определять категорию вакансии по её названию и описанию. Пользователь может загрузить новые данные, изучить навыки, найти похожие вакансии и проверить классификацию нового текста».''')
    with st.expander('2. Данные и качество'):
        st.markdown('''**Что показать:** вкладку «Обзор», график категорий и компаний.\n\n**Что сказать:** «Основной корпус содержит 22 634 вакансии, 41 категорию и 4 811 компаний. Я удалил пустые, короткие и повторяющиеся описания. Количество вакансий на класс ограничено, поэтому график показывает структуру исследовательской выборки, а не доли всего рынка».''')
    with st.expander('3. Предобработка текста'):
        st.markdown('''**Что показать:** вкладку «Навыки и поиск».\n\n**Что сказать:** «HTML из описаний удаляется, пропуски обрабатываются, текст названия объединяется с описанием. Для поиска используется TF-IDF. Навыки извлекаются словарным правилом, поэтому это аналитический индикатор упоминания, а не подтверждение обязательности навыка».''')
    with st.expander('4. Сравнение ML-моделей'):
        st.markdown('''**Что показать:** вкладку «Модели».\n\n**Что сказать:** «Я сравнил baseline most-frequent, логистическую регрессию и LinearSVC с униграммами, биграммами и символьными n-граммами. Выбор выполнялся по macro-F1 на трёх групповых разбиениях. Биграммы помогают учитывать устойчивые сочетания слов, например названия технологий и ролей».''')
    with st.expander('5. Честная проверка качества'):
        st.markdown('''**Что показать:** финальную метрику и список ошибок.\n\n**Что сказать:** «20 процентов компаний были оставлены в независимом test. Компании между обучением и тестом не пересекаются, поэтому модель не может просто запомнить работодателя. Итоговый macro-F1 равен 0,783, accuracy — 0,785. Ошибки возникают из-за пересечения категорий и неоднозначных описаний».''')
    with st.expander('6. Обучение без учителя и динамика'):
        st.markdown('''**Что показать:** вкладку «Структура рынка».\n\n**Что сказать:** «Дополнительно я применил кластеризацию KMeans после снижения размерности SVD. Кластеры строятся без использования целевой категории и показывают похожие текстовые профили вакансий. Число кластеров выбирается по silhouette score. Ниже показана динамика категорий по годам, но она зависит от полноты исторического корпуса».''')
    with st.expander('7. Работа на новой вакансии'):
        st.markdown('''**Что показать:** вкладку «Новая вакансия» и вставить описание.\n\n**Что сказать:** «Теперь проверю готовый pipeline на новом тексте, который не вводился вручную в обучение. Модель выбирает наиболее вероятную известную категорию. Если разница между решениями мала, интерфейс предупреждает о низкой уверенности и рекомендует ручную проверку».''')
    with st.expander('8. Ограничения и итог'):
        st.markdown('''**Что сказать:** «Проект рассчитан на англоязычные IT-вакансии, а целевая категория взята из исходного датасета и может быть неоднозначной. Модель не оценивает зарплату и не заменяет рекрутера. Практическая ценность проекта — воспроизводимый анализ данных, сравнение методов и возможность обработать новый CSV по той же схеме».''')
with tabs[0]:
    if 'label' in df:
        st.bar_chart(df.label.value_counts())
    st.caption('Исследовательский корпус ограничен по числу вакансий на класс: частоты не оценивают доли всего рынка.')
    st.bar_chart(df.company.value_counts().head(15))
    st.dataframe(df[[c for c in ['title', 'company', 'location', 'url'] if c in df]], use_container_width=True)
    st.download_button('Скачать очищенные данные', df.to_csv(index=False).encode('utf-8-sig'), 'clean_jobs.csv')
with tabs[1]:
    counts = {s: int(df.text.str.contains(r'(?i)(?<!\w)' + re.escape(s) + r'(?!\w)', regex=True).sum()) for s in SKILLS}
    st.bar_chart(pd.Series(counts).sort_values(ascending=False))
    st.caption('Словарное извлечение: упоминание навыка не обязательно означает требование.')
    query = st.text_input('Поиск по навыкам и опыту', 'python sql machine learning')
    if query.strip():
        vectorizer, matrix = search_index(tuple(df.text))
        scores = cosine_similarity(vectorizer.transform([query]), matrix).ravel()
        if scores.max() == 0:
            st.info('Совпадений нет. Попробуйте английские названия навыков.')
        else:
            st.dataframe(df.assign(similarity=scores).sort_values('similarity', ascending=False)[['title', 'company', 'similarity']].head(10))
with tabs[2]:
    if (ROOT / 'reports/cv_results.csv').exists():
        st.subheader('Выбор модели: групповая кросс-валидация')
        st.dataframe(pd.read_csv(ROOT / 'reports/cv_results.csv'))
        st.subheader('Независимая проверка выбранной модели')
        st.json((ROOT / 'reports/final_evaluation.json').read_text())
        st.dataframe(pd.read_csv(ROOT / 'reports/per_class.csv'))
        errors = pd.read_csv(ROOT / 'reports/holdout_predictions.csv')
        st.write('Примеры ошибок')
        st.dataframe(errors[errors.label != errors.prediction].head(30))
    st.warning('Категории заданы источником. Корпус исторический и англоязычный; оценки не гарантируют качество на новых рынках и языках.')
    st.write('Компании разделены между выборками. TF-IDF обучается внутри каждого fold; финальный test не участвует в выборе модели.')
with tabs[3]:
    st.subheader('Группы вакансий без использования целевой категории')
    if (ROOT / 'reports/clustering.csv').exists():
        clustering = pd.read_csv(ROOT / 'reports/clustering.csv')
        st.dataframe(clustering)
        best = clustering.loc[clustering.silhouette.idxmax()]
        st.info(f"Лучшее число кластеров по silhouette score: {int(best.k)}. Кластеры описывают текстовые профили и не являются официальными профессиями.")
        if (ROOT / 'reports/cluster_profiles.csv').exists():
            st.caption('Пять самых частых категорий внутри каждого найденного кластера')
            st.dataframe(pd.read_csv(ROOT / 'reports/cluster_profiles.csv'))
    if 'date' in df:
        trend = df.assign(year=pd.to_datetime(df.date, errors='coerce', utc=True).dt.year).dropna(subset=['year']).groupby(['year', 'label']).size().reset_index(name='vacancies')
        top = df.label.value_counts().head(8).index
        st.line_chart(trend[trend.label.isin(top)].pivot(index='year', columns='label', values='vacancies').fillna(0))
        st.caption('Динамика показана внутри исследовательского корпуса; разные годы имеют различную полноту данных.')
with tabs[3]:
    text = st.text_area('Название и описание вакансии')
    if st.button('Классифицировать'):
        path = ROOT / 'models/selected.joblib'
        if len(text.strip()) < 40:
            st.error('Введите минимум 40 символов.')
        elif not path.exists():
            st.error('Сначала запустите обучение.')
        else:
            model = joblib.load(path)
            prediction = model.predict([text])[0]
            st.success(str(prediction))
            if hasattr(model[-1], 'decision_function'):
                margins = model.decision_function([text])[0]
                confidence = float(sorted(margins)[-1] - sorted(margins)[-2]) if len(margins) > 1 else 0.0
                if confidence < 0.15:
                    st.warning('Низкая уверенность: описание близко к нескольким категориям, результат нужно проверить вручную.')
                else:
                    st.caption(f'Относительная уверенность по разнице отступов: {confidence:.2f}.')
            st.caption('Модель всегда выбирает известный класс; неподходящая тематика и другой язык могут давать ошибку.')
