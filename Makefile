.PHONY: verify test lock mlflow-log serve-smoke drift-check

PYTHON ?= python3

verify:
	$(PYTHON) scripts/verify_pipeline.py

test:
	cd notebooks && $(PYTHON) -m pytest -v tests/test_harness.py

lock:
	$(PYTHON) -m pip freeze > requirements.lock
	sha256sum requirements.lock > requirements.lock.sha256

mlflow-log:
	$(PYTHON) scripts/log_mlflow_run.py

serve-smoke:
	$(PYTHON) scripts/serve_cli.py --smoke-test

drift-check:
	$(PYTHON) scripts/check_drift.py
