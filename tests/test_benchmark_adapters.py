from omninas_lab.models.search_space import architecture_from_config, default_search_space
from omninas_lab.benchmarks.adapters import build_adapter

def test_adapters_return_metrics():
    space = default_search_space()
    cfg = {k: v[0] for k, v in space.items()}
    arch = architecture_from_config(cfg)
    for name in ["surrogate", "nasbench201", "natsbench", "hw_nas_bench"]:
        adapter = build_adapter(name)
        out = adapter.evaluate(arch)
        assert "val_accuracy" in out.metrics
        assert "latency_ms" in out.metrics
