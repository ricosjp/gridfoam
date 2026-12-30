.DEFAULT_GOAL := help

CUDA_TAG ?= cu124
PERF_DEVICES ?= cpu cuda
PERF_ARGS ?=
BENCHMARK_ARGS ?=
PROFILE_ARGS ?=

# Use "## Heading" for groups and "target: ## Description" for public commands.
.PHONY: help
help:
	@echo "Usage: make <target> [VARIABLE=value ...]"
	@awk -F ':.*## ' '\
		/^## / { printf "\n%s\n", substr($$0, 4) } \
		/^[a-z][a-z0-9-]*:.*## / { printf "  %-22s %s\n", $$1, $$2 }' $(firstword $(MAKEFILE_LIST))
	@echo
	@echo "CUDA_TAG=$(CUDA_TAG) (cpu, cu118 or cu124)"
	@echo "PERF_DEVICES='$(PERF_DEVICES)'"
	@echo "Use PERF_ARGS for both tools, BENCHMARK_ARGS or PROFILE_ARGS for one."
	@echo "Example: make perf-time PERF_DEVICES=cpu PERF_ARGS='--steps 2 --cpu-threads 4'"

## Environment
.PHONY: env-info env-install env-install-dev env-reset
env-info: ## Show system, uv and Python versions
	@uv run python3 -c "import platform; print(platform.system(), platform.release(), platform.version())"
	@uv --version
	@uv run python3 --version
	@uv run python3 -m pip --version 2>/dev/null || echo "pip unavailable (optional)"

env-install: ## Install project dependencies for CUDA_TAG
	uv sync --refresh --reinstall --extra $(CUDA_TAG)

env-install-dev: ## Install project and development dependencies
	uv sync --refresh --reinstall --extra $(CUDA_TAG) --group dev

env-reset: ## Delete .venv and uv.lock
	rm -r ./.venv || true
	rm uv.lock || true

## Checks and documentation
.PHONY: lint test-cpu test-gpu test-slow test-coverage docs
lint: ## Check types, style, formatting and import boundaries
	uv run pyrefly check
	uv run ruff check --output-format=full
	uv run ruff check src/gridfoam tests/profile --select D --ignore D1 --extend-select D212
	uv run ruff format --diff
	uv run lint-imports

test-cpu: ## Run the default CPU suite with type checks and coverage
	GRIDFOAM_RUNTIME_TYPE_CHECKS=1 uv run pytest tests \
		--cov=src --cov-report term-missing --cov-fail-under=90 --durations 5

test-gpu: ## Compare CUDA and CPU results with runtime type checks
	GRIDFOAM_RUNTIME_TYPE_CHECKS=1 uv run pytest tests \
		-o addopts= --import-mode=importlib \
		-m "gpu and not benchmark and not profile" --durations 5

test-slow: ## Run tests marked slow
	MPLBACKEND=Agg uv run pytest tests \
		-o addopts= --import-mode=importlib -m slow --no-cov --durations 5

test-coverage: ## Measure branch coverage and write HTML/JSON reports
	OMP_NUM_THREADS=1 MPLBACKEND=Agg uv run pytest tests \
		--cov=gridfoam --cov-branch --cov-report=term-missing --cov-report=html \
		--cov-report=json:htmlcov/coverage.json --cov-fail-under=90 --durations=5

docs: ## Build Sphinx HTML in docs/build with case plots
	rm -rf docs/build docs/source/api_reference/generated
	uv run sphinx-build -b html -W --keep-going docs/source docs/build

# Run each case in a fresh process, in path order. Operator cases use scripts.
define run_cases
	@set -eu; \
	find "$(1)" -name run.py | sort | while IFS= read -r script; do \
		echo "==> $$script"; \
		if [ "$(2)" = script ]; then \
			MPLBACKEND=Agg uv run python "$$script"; \
		else \
			module=$$(echo "$${script%.py}" | tr / .); \
			MPLBACKEND=Agg uv run python -m "$$module"; \
		fi; \
	done
endef

## Verification, validation and examples
.PHONY: verify validate example-optimize example-sensitivity
verify: ## Run all verification cases
	$(call run_cases,verifications)

validate: ## Run all validation cases
	$(call run_cases,validations)

example-optimize: ## Run the optimization examples
	$(call run_cases,examples/optimize)

example-sensitivity: ## Run the sensitivity examples
	$(call run_cases,examples/sensitivity)

## Performance
.PHONY: perf-benchmark perf-openfoam perf-time perf-memory perf-all perf-export
perf-benchmark: ## Benchmark gridfoam and OpenFOAM across mesh sizes
	GRIDFOAM_RUNTIME_TYPE_CHECKS=0 uv run python -m tests.profile.benchmark_resolution \
		--devices $(PERF_DEVICES) $(PERF_ARGS) $(BENCHMARK_ARGS)

perf-openfoam: ## Benchmark OpenFOAM only
	GRIDFOAM_RUNTIME_TYPE_CHECKS=0 uv run python -m tests.profile.benchmark_resolution \
		openfoam $(PERF_ARGS) $(BENCHMARK_ARGS)

perf-time: ## Profile run time
perf-memory: ## Profile memory use
perf-time perf-memory:
	GRIDFOAM_RUNTIME_TYPE_CHECKS=0 uv run python -m tests.profile.run_profiles \
		$(@:perf-%=%) --devices $(PERF_DEVICES) $(PERF_ARGS) $(PROFILE_ARGS)

perf-all: perf-benchmark perf-time perf-memory ## Run the benchmark and both profiles

perf-export: ## Copy a local summary into docs/benchmarks (RUN=<id>)
	uv run python -m tests.profile.history "$$RUN"

## Experiments
.PHONY: experiment-gf-vs-of experiment-gf-vs-of-plot experiment-re-vs-cd experiment-re-vs-cd-plot experiment-operator
experiment-gf-vs-of: ## Run examples enabled in gf_vs_of/parameters.yml (EXPERIMENT_ARGS)
	GRIDFOAM_RUNTIME_TYPE_CHECKS=0 uv run python -m experiments.gf_vs_of.run $(EXPERIMENT_ARGS)

experiment-gf-vs-of-plot: ## Compare native slices and matched fields (EXPERIMENT_ARGS)
	uv run python -m experiments.gf_vs_of.plot $(EXPERIMENT_ARGS)

experiment-re-vs-cd: ## Run missing drag cases by shape, Re and mesh (EXPERIMENT_ARGS)
	GRIDFOAM_RUNTIME_TYPE_CHECKS=0 uv run python -m experiments.re_vs_cd.run $(EXPERIMENT_ARGS)

experiment-re-vs-cd-plot: ## Plot Re-Cd or select slices, diagnostics, all or grid (EXPERIMENT_ARGS)
	uv run python -m experiments.re_vs_cd.plot $(EXPERIMENT_ARGS)

experiment-operator: ## Run the operator experiments
	$(call run_cases,experiments/operator,script)

## Docker
.PHONY: docker-push
docker-push: ## Build and publish the CPU and GPU CI images
	$(MAKE) -f Makefile.docker push
