
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Any

from omninas_lab.models.search_space import Architecture
from omninas_lab.benchmarks.surrogate import evaluate_architecture
from omninas_lab.benchmarks.benchmark_spaces import (
    encode_for_hwnasbench,
    encode_for_nasbench201,
    encode_for_natsbench_size,
)
from omninas_lab.benchmarks.query_backends import (
    BackendStatus,
    query_hwnasbench,
    query_nasbench201,
    query_natsbench,
)


@dataclass
class BenchmarkResult:
    benchmark: str
    dataset: str
    metrics: Dict[str, float]
    metadata: Dict[str, Any]


class BenchmarkAdapter:
    name: str = "abstract"

    def evaluate(self, arch: Architecture, dataset: str = "cifar10") -> BenchmarkResult:
        raise NotImplementedError


class SurrogateAdapter(BenchmarkAdapter):
    name = "surrogate"

    def evaluate(self, arch: Architecture, dataset: str = "cifar10") -> BenchmarkResult:
        metrics = evaluate_architecture(arch)
        return BenchmarkResult(
            benchmark=self.name,
            dataset=dataset,
            metrics=metrics,
            metadata={
                "source": "bundled_surrogate",
                "fidelity": "preview",
                "backend_ready": False,
            },
        )


class NASBench201Adapter(BenchmarkAdapter):
    name = "nasbench201"

    def __init__(self, data_path: Optional[str] = None) -> None:
        self.data_path = data_path

    def evaluate(self, arch: Architecture, dataset: str = "cifar10") -> BenchmarkResult:
        arch_str = encode_for_nasbench201(arch)
        status, payload = query_nasbench201(arch_str=arch_str, dataset=dataset, data_path=self.data_path)
        if status.available:
            return BenchmarkResult(
                benchmark=self.name,
                dataset=dataset,
                metrics=payload["metrics"],
                metadata={
                    "source": "nasbench201_api",
                    "fidelity": "tabular",
                    "arch_str": arch_str,
                    "backend_ready": True,
                    "backend_status": status.reason,
                },
            )
        metrics = dict(evaluate_architecture(arch))
        bonus = {"cifar10": 0.008, "cifar100": -0.012, "imagenet16-120": -0.022}.get(dataset, 0.0)
        metrics["val_accuracy"] = round(max(0.1, min(0.99, metrics["val_accuracy"] + bonus)), 4)
        metrics["robust_accuracy"] = round(max(0.1, min(0.99, metrics["robust_accuracy"] + 0.5 * bonus)), 4)
        return BenchmarkResult(
            benchmark=self.name,
            dataset=dataset,
            metrics=metrics,
            metadata={
                "source": "fallback_preview",
                "fidelity": "preview",
                "arch_str": arch_str,
                "backend_ready": False,
                "backend_status": status.reason,
                "note": "Install NAS-Bench-201 API and dataset to replace preview metrics with tabular benchmark metrics.",
            },
        )


class NATSBenchAdapter(BenchmarkAdapter):
    name = "natsbench"

    def __init__(self, data_path: Optional[str] = None, search_space: str = "size") -> None:
        self.data_path = data_path
        self.search_space = search_space

    def evaluate(self, arch: Architecture, dataset: str = "cifar10") -> BenchmarkResult:
        encoded = encode_for_natsbench_size(arch)
        status, payload = query_natsbench(size_config=encoded, dataset=dataset, data_path=self.data_path)
        if status.available:
            return BenchmarkResult(
                benchmark=self.name,
                dataset=dataset,
                metrics=payload["metrics"],
                metadata={
                    "source": "natsbench_api",
                    "fidelity": "tabular",
                    "backend_ready": True,
                    "backend_status": status.reason,
                    "size_config": encoded,
                    "search_space": self.search_space,
                },
            )
        metrics = dict(evaluate_architecture(arch))
        size_penalty = 0.004 if arch.width >= 48 else -0.002
        metrics["val_accuracy"] = round(max(0.1, min(0.99, metrics["val_accuracy"] + size_penalty)), 4)
        return BenchmarkResult(
            benchmark=self.name,
            dataset=dataset,
            metrics=metrics,
            metadata={
                "source": "fallback_preview",
                "fidelity": "preview",
                "backend_ready": False,
                "backend_status": status.reason,
                "size_config": encoded,
                "search_space": self.search_space,
            },
        )


class HWNASBenchAdapter(BenchmarkAdapter):
    name = "hw_nas_bench"

    def __init__(self, data_path: Optional[str] = None, target_device: str = "edge_gpu") -> None:
        self.data_path = data_path
        self.target_device = target_device

    def evaluate(self, arch: Architecture, dataset: str = "cifar10") -> BenchmarkResult:
        arch_key = encode_for_hwnasbench(arch)
        status, payload = query_hwnasbench(
            arch_key=arch_key,
            dataset=dataset,
            target_device=self.target_device,
            data_path=self.data_path,
        )
        if status.available:
            return BenchmarkResult(
                benchmark=self.name,
                dataset=dataset,
                metrics=payload["metrics"],
                metadata={
                    "source": "hw_nas_bench_api",
                    "fidelity": "tabular_hardware",
                    "backend_ready": True,
                    "backend_status": status.reason,
                    "arch_key": arch_key,
                    "target_device": self.target_device,
                },
            )
        metrics = dict(evaluate_architecture(arch))
        device_multiplier = {
            "edge_gpu": 1.0,
            "raspi4": 1.7,
            "fpga": 0.82,
            "asic": 0.63,
        }.get(self.target_device, 1.0)
        metrics["latency_ms"] = round(metrics["latency_ms"] * device_multiplier, 3)
        metrics["energy_j"] = round(metrics["energy_j"] * (0.9 + 0.2 * device_multiplier), 3)
        return BenchmarkResult(
            benchmark=self.name,
            dataset=dataset,
            metrics=metrics,
            metadata={
                "source": "fallback_preview",
                "fidelity": "preview",
                "backend_ready": False,
                "backend_status": status.reason,
                "arch_key": arch_key,
                "target_device": self.target_device,
            },
        )


def build_adapter(name: str, **kwargs) -> BenchmarkAdapter:
    name = name.lower()
    if name == "surrogate":
        return SurrogateAdapter()
    if name == "nasbench201":
        return NASBench201Adapter(data_path=kwargs.get("data_path"))
    if name == "natsbench":
        return NATSBenchAdapter(
            data_path=kwargs.get("data_path"),
            search_space=kwargs.get("search_space", "size"),
        )
    if name in {"hw_nas_bench", "hwnasbench"}:
        return HWNASBenchAdapter(
            data_path=kwargs.get("data_path"),
            target_device=kwargs.get("target_device", "edge_gpu"),
        )
    raise ValueError(f"Unknown benchmark adapter: {name}")
