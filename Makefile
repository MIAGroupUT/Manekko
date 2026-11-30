PY ?= python
SOURCES := med_adapt nnunetv2 train.py

.PHONY: help format lint smoke

help:
	@echo "make lint    Check Python 3.12 style"
	@echo "make format  Apply Python 3.12 style"
	@echo "make smoke   Run synthetic pretraining on CPU"

format:
	$(PY) -m ruff check --fix --select E401,I $(SOURCES)
	$(PY) -m ruff format $(SOURCES)

lint:
	$(PY) -m ruff check $(SOURCES)
	$(PY) -m ruff format --check $(SOURCES)

smoke:
	OMP_NUM_THREADS=2 $(PY) train.py --config configs/ddp_0_om.json --smoke-test
