
from omninas_lab.search.random_search import run_random_search


def test_search_produces_ordered_results():
    runs = run_random_search(trials=12, seed=1)
    assert len(runs) == 12
    assert runs[0]['objective'] >= runs[-1]['objective']
    assert 'signature' in runs[0]
