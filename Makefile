
.PHONY: study test

study:
	PYTHONPATH=src python scripts/run_sample_study.py

test:
	PYTHONPATH=src pytest -q

benchmark-backed-report:
	python scripts/bootstrap_real_backends.py
	python scripts/run_real_backend_campaign.py
	python scripts/render_benchmark_backed_boards.py
