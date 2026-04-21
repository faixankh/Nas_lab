from omninas_lab.supernet.one_shot import sample_path
from omninas_lab.predictors.zero_cost import compute_zero_cost_proxies
from omninas_lab.predictors.surrogate_models import predict_metrics
from omninas_lab.search.multi_fidelity import run_successive_halving


def test_one_shot_path_contains_expected_fields():
    arch = sample_path(3)
    assert 'arch_id' in arch
    assert 'ops' in arch and len(arch['ops']) == 4
    assert arch['params_m'] > 0


def test_proxy_and_surrogate_pipeline():
    arch = sample_path(5)
    proxies = compute_zero_cost_proxies(arch)
    pred = predict_metrics(arch, proxies.score)
    assert proxies.score > 0
    assert pred.val_accuracy > pred.robust_accuracy
    assert pred.energy_mj > 0


def test_successive_halving_returns_scored_rows():
    rows = run_successive_halving([sample_path(i) for i in range(16)])
    assert rows
    assert all('composite_score' in row for row in rows)
