from omninas_lab.models.search_space import Architecture
from omninas_lab.benchmarks.benchmark_spaces import encode_for_nasbench201, encode_for_natsbench_size

def test_encoders_nonempty():
    arch = Architecture(6, 32, 2, 16, "skip", "conv3x3", "avgpool", 1, 160)
    assert "skip_connect" in encode_for_nasbench201(arch)
    assert ":" in encode_for_natsbench_size(arch)
