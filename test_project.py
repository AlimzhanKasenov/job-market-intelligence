import pandas as pd
import pytest
from project import prepare, clean

def test_schema():
    with pytest.raises(ValueError):
        prepare(pd.DataFrame({'x': [1]}))

def test_clean_and_deduplicate():
    text = '<p>' + 'Python developer requirements ' * 4 + '</p>'
    df = prepare(pd.DataFrame({'position': ['Developer', 'Other'], 'description': [text, text]}))
    assert len(df) == 1
    assert '<p>' not in df.description.iloc[0]
    assert df.company.iloc[0] == 'unknown'

def test_empty():
    with pytest.raises(ValueError):
        prepare(pd.DataFrame({'title': ['x'], 'description': [None]}))

def test_alias_does_not_duplicate_title():
    df = prepare(pd.DataFrame({'title': ['Engineer'], 'position': ['Other'], 'description': ['Python developer requirements ' * 4]}))
    assert df.title.iloc[0] == 'Engineer'

def test_punctuation_is_not_valid_text():
    with pytest.raises(ValueError):
        prepare(pd.DataFrame({'title': ['x'], 'description': ['!' * 100]}))
