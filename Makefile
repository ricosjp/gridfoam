# Torch extra: cpu, cu118, or cu124. Do not combine cpu with a CUDA extra.
CUDA_TAG ?= cu124

# Performance tools run CPU and CUDA sequentially by default.
PERF_DEVICES ?= cpu cuda
PERF_ARGS ?=
BENCHMARK_ARGS ?=
PROFILE_ARGS ?=

.PHONY: help
help:
	@echo "install / dev-install   uv sync (CUDA_TAG=$(CUDA_TAG))"
	@echo "lint                    pyrefly check, ruff check, ruff format, lint-imports"
	@echo "cpu-test                default pytest with runtime type checks (excludes slow/profile/benchmark/gpu)"
	@echo "gpu-test                pytest -m gpu (CUDA agreement)"
	@echo "coverage                pytest with branch coverage and HTML/JSON reports"
	@echo "slow-test               pytest -m slow"
	@echo "verification            every verifications/**/run.py"
	@echo "validation              every validations/**/run.py"
	@echo "document                Sphinx HTML (runs verification and validation plots)"
	@echo "benchmark               pytest-benchmark OpenFOAM/CPU/CUDA sweep, CSV + plot"
	@echo "benchmark-openfoam      force OpenFOAM resolution sweep"
	@echo "profile-time / profile-memory  CPU/CUDA reports in outputs/{time,memory}"
	@echo "  PERF_DEVICES=cpu|cuda  PERF_ARGS='--steps 2 --cpu-threads 4'"
	@echo "experiment-gf-vs-of     OpenFOAM vs gridfoam slice comparison"
	@echo "experiment-re-vs-cd     sphere Re–Cd sweep"

.PHONY: reset
reset:
	rm -r ./.venv || true
	rm uv.lock || true

.PHONY: show_system
show_system:
	@uv run python3 -c "import platform; print(platform.system(), platform.release(), platform.version())"
	@uv --version
	@uv run python3 --version
	@uv run python3 -m pip --version || true

.PHONY: install
install:
	uv sync --refresh --reinstall --extra ${CUDA_TAG}

.PHONY: dev-install
dev-install:
	uv sync --refresh --reinstall --extra ${CUDA_TAG} --group dev

.PHONY: lint
lint:
	uv run pyrefly check
	uv run ruff check --output-format=full
	uv run ruff check src/gridfoam tests/profile --select D --ignore D1 --extend-select D212
	uv run ruff format --diff
	uv run lint-imports

.PHONY: cpu-test
cpu-test:
	GRIDFOAM_RUNTIME_TYPE_CHECKS=1 uv run pytest tests --cov=src --cov-report term-missing --cov-fail-under=90 --durations 5

.PHONY: gpu-test
gpu-test:
	GRIDFOAM_RUNTIME_TYPE_CHECKS=1 uv run pytest tests -o addopts= --import-mode=importlib -m gpu --no-cov --durations 5

.PHONY: coverage
coverage:
	OMP_NUM_THREADS=1 MPLBACKEND=Agg uv run pytest tests --cov=gridfoam --cov-branch --cov-report=term-missing --cov-report=html --cov-report=json:htmlcov/coverage.json --cov-fail-under=90 --durations=5

.PHONY: slow-test
slow-test:
	MPLBACKEND=Agg uv run pytest tests -o addopts= --import-mode=importlib -m slow --no-cov --durations 5

.PHONY: document
document:
	rm -rf docs/build docs/source/api_reference/generated
	uv run sphinx-build -b html -W --keep-going docs/source docs/build

.PHONY: benchmark
benchmark:
	GRIDFOAM_RUNTIME_TYPE_CHECKS=0 uv run python -m tests.profile.benchmark_resolution --devices $(PERF_DEVICES) $(PERF_ARGS) $(BENCHMARK_ARGS)

.PHONY: benchmark-openfoam
benchmark-openfoam:
	GRIDFOAM_RUNTIME_TYPE_CHECKS=0 uv run python -m tests.profile.benchmark_resolution openfoam $(PERF_ARGS) $(BENCHMARK_ARGS)

.PHONY: profile-time
profile-time:
	GRIDFOAM_RUNTIME_TYPE_CHECKS=0 uv run python -m tests.profile.run_profiles time --devices $(PERF_DEVICES) $(PERF_ARGS) $(PROFILE_ARGS)

.PHONY: profile-memory
profile-memory:
	GRIDFOAM_RUNTIME_TYPE_CHECKS=0 uv run python -m tests.profile.run_profiles memory --devices $(PERF_DEVICES) $(PERF_ARGS) $(PROFILE_ARGS)

.PHONY: experiment-gf-vs-of
experiment-gf-vs-of:
	GRIDFOAM_RUNTIME_TYPE_CHECKS=0 uv run python experiments/gf_vs_of/run.py

.PHONY: experiment-re-vs-cd
experiment-re-vs-cd:
	GRIDFOAM_RUNTIME_TYPE_CHECKS=0 uv run python experiments/re_vs_cd/run.py

.PHONY: performance_check
performance_check: benchmark profile-time profile-memory

.PHONY: verification
verification:
	@set -eu; \
	scripts=$$(find verifications -name run.py | sort); \
	for script in $$scripts; do \
		echo "==> $$script"; \
		module=$$(echo "$$script" | sed -e "s/\.py$$//" -e "s|/|.|g"); \
		MPLBACKEND=Agg uv run python -m "$$module"; \
	done

.PHONY: validation
validation:
	@set -eu; \
	scripts=$$(find validations -name run.py | sort); \
	for script in $$scripts; do \
		echo "==> $$script"; \
		module=$$(echo "$$script" | sed -e "s/\.py$$//" -e "s|/|.|g"); \
		MPLBACKEND=Agg uv run python -m "$$module"; \
	done

.PHONY: optimize
optimize:
	@set -eu; \
	scripts=$$(find examples/optimize -name run.py | sort); \
	for script in $$scripts; do \
		echo "==> $$script"; \
		module=$$(echo "$$script" | sed -e "s/\.py$$//" -e "s|/|.|g"); \
		MPLBACKEND=Agg uv run python -m "$$module"; \
	done

.PHONY: sensitivity
sensitivity:
	@set -eu; \
	scripts=$$(find examples/sensitivity -name run.py | sort); \
	for script in $$scripts; do \
		echo "==> $$script"; \
		module=$$(echo "$$script" | sed -e "s/\.py$$//" -e "s|/|.|g"); \
		MPLBACKEND=Agg uv run python -m "$$module"; \
	done

.PHONY: operator
operator:
	@set -eu; \
	scripts=$$(find experiments/operator -name run.py | sort); \
	for script in $$scripts; do \
		echo "==> $$script"; \
		MPLBACKEND=Agg uv run python "$$script"; \
	done

.PHONY: push_docker_images
push_docker_images: 
	make -f Makefile.docker push
