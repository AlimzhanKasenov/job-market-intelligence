from streamlit.testing.v1 import AppTest

def test_app_starts():
    app = AppTest.from_file('app.py').run(timeout=30)
    assert not app.exception
    assert len(app.tabs) == 6

def test_prediction_and_empty_input():
    app = AppTest.from_file('app.py').run(timeout=60)
    app.text_area[0].set_value('We need a Python developer with Django, SQL and Linux experience to build backend services.').run(timeout=60)
    app.button[0].click().run(timeout=60)
    assert not app.exception
    assert len(app.success) == 1

def test_empty_input():
    app = AppTest.from_file('app.py').run(timeout=60)
    app.button[0].click().run(timeout=60)
    assert len(app.error) == 1

def test_unknown_query():
    app = AppTest.from_file('app.py').run(timeout=60)
    app.text_input[0].set_value('zzzzzzzzqqqqqqqqq').run(timeout=60)
    assert not app.exception
    assert len(app.info) >= 1
