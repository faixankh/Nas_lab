from omninas_lab.models.search_space import Architecture
from omninas_lab.benchmarks.adapters import build_adapter

def test_preview_metadata_exposed():
    arch = Architecture(6, 32, 2, 16, "skip", "conv3x3", "avgpool", 1, 160)
    adapter = build_adapter("nasbench201")
    result = adapter.evaluate(arch, dataset="cifar10")
    assert "backend_ready" in result.metadata
    assert "fidelity" in result.metadata
