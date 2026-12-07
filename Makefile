SHELL := /bin/bash
.DEFAULT_GOAL := all
PYTHON ?= python3
PY := .venv/bin/python
TORCH_INDEX ?= https://download.pytorch.org/whl/cu128
TORCH_VERSION ?= 2.8.0
WORKER ?= all
FILE ?= exchange/results.zip
ACTION ?= fit
SPLIT ?= random_test
CORE_FLAG = $(if $(filter 1,$(CORE_ONLY)),--core-only,)
export TOKENIZERS_PARALLELISM := false
export HF_HUB_DISABLE_TELEMETRY := 1
export PYTHONUNBUFFERED := 1
.PHONY: all setup data doctor smoke core worker-a worker-b select ablations freeze evaluate analyze manual benchmark status resume run redo export import inspect test notebooks

# The stamp prevents reinstalling on every command. Override PYTHON if needed.
.venv/.installed: requirements.txt
	$(PYTHON) -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install torch==$(TORCH_VERSION) --index-url $(TORCH_INDEX)
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip freeze > .venv/installed-versions.txt
	touch $@
setup: .venv/.installed
data: setup
	$(PY) run.py data
doctor: setup
	$(PY) run.py doctor
smoke: data doctor
	$(PY) run.py smoke $(if $(filter 1,$(FORCE)),--force,)
core: data doctor
	$(PY) run.py core --worker $(WORKER)
worker-a: data doctor
	$(PY) run.py core --worker a
worker-b: data doctor
	$(PY) run.py core --worker b
select: setup
	$(PY) run.py select $(CORE_FLAG)
ablations: setup
	$(PY) run.py ablations --worker $(WORKER)
freeze: setup
	$(PY) run.py freeze
evaluate: setup
	$(PY) run.py evaluate --worker $(WORKER) $(if $(filter 1,$(FORCE)),--force,)
analyze: setup
	$(PY) run.py analyze
manual: setup
	$(PY) run.py manual
benchmark: setup
	$(PY) run.py benchmark
status:
	$(if $(wildcard $(PY)),$(PY),$(PYTHON)) run.py status
resume: data doctor
	$(PY) run.py resume --worker $(WORKER) $(CORE_FLAG)
run: setup
	$(PY) run.py run --id "$(ID)" --action $(ACTION)
redo: setup
	$(PY) run.py redo --id "$(ID)" --action $(ACTION)
export: setup
	$(PY) run.py export --file "$(FILE)"
import: setup
	$(PY) run.py import --file "$(FILE)" $(if $(filter 1,$(REPLACE)),--replace,)
inspect: setup
	$(PY) run.py inspect --id "$(ID)" --doc "$(DOC)" --split $(SPLIT)
test: setup
	$(PY) -m pytest -q
notebooks: setup
	$(PY) -m jupyterlab notebooks
all: data doctor
	$(PY) run.py all --worker $(WORKER) $(CORE_FLAG)
