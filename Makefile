# Shortcuts for the Crop Reflection RAG pipeline.
#
# Local venv (default):   make ingest
# Through Docker instead:  make ingest PY="docker compose run --rm app python"
#
# Run `make help` to list commands.

PY ?= python

.PHONY: help fetch kb prepare curate ingest retrieve check diagnose pilot subset validate \
	benchmark plots demo up build smoke test claude-test validation-test harness verify report

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

fetch:  ## Download a labelled PlantVillage image pool from HF (PER_CLASS=50)
	$(PY) cli.py fetch-images --per-class $(or $(PER_CLASS),50)

kb:  ## Download authoritative crop-disease PDFs into the knowledge base
	$(PY) cli.py fetch-kb

prepare:  ## Scaffold ground_truth.csv from a LOCAL folder:  make prepare DATASET=/path
	$(PY) cli.py prepare-data $(DATASET) --per-class $(or $(PER_CLASS),20)

curate:  ## Rebuild ground_truth.csv (100 cases) from the fetched pool
	$(PY) -m src.rag.curate_ground_truth

ingest:  ## Build the Chroma index from KB PDFs
	$(PY) cli.py ingest

retrieve:  ## Inspect retrieval:  make retrieve Q="early blight tomato"
	$(PY) cli.py retrieve "$(Q)"

check:  ## GATE: verify key + KB + index + images are ready
	$(PY) cli.py check

diagnose:  ## Diagnose one image:  make diagnose IMG=path.jpg SYS=b
	$(PY) cli.py diagnose $(IMG) --system $(or $(SYS),b)

pilot:  ## COST GATE: small paid run that projects full cost (CASES=8)
	$(PY) cli.py pilot $(or $(CASES),8)

subset:  ## Generate judge-validation subset + judge labels
	$(PY) cli.py make-validation-subset $(or $(CASES),13)

validate:  ## GATE: Cohen's kappa of the LLM judge vs humans
	$(PY) cli.py validate-judge

benchmark:  ## Run the full A-vs-B benchmark + stats
	$(PY) cli.py benchmark

plots:  ## Generate Chapter 4 figures from benchmark results
	$(PY) cli.py plots

demo:  ## Launch the Streamlit app locally
	$(PY) cli.py demo

up:  ## Start the demo via Docker (http://localhost:8501)
	docker compose up app

build:  ## Build the Docker image
	docker compose build

smoke:  ## Run the end-to-end smoke test (mocked LLM, no API/index)
	$(PY) tests/smoke_test.py

test:  ## Byte-compile all Python (quick sanity check)
	$(PY) -m compileall -q cli.py config src eval tests docs

report:  ## Rebuild docs/report/thesis.pdf from thesis.md (needs Chrome + internet)
	$(PY) docs/build_report.py

claude-test:  ## Test the Claude subscription support with a stand-in CLI (free)
	$(PY) tests/test_claude_support.py

validation-test:  ## Test the judge-validation labelling sheet and page (free)
	$(PY) tests/test_validation_subset.py
	$(PY) tests/test_labelling_page.py

harness:  ## Check agent files and documentation links (stdlib only)
	$(PY) tests/check_harness.py

verify:  ## Run every free check in parallel: test + smoke + claude-test + validation-test + harness
	$(MAKE) -j5 test smoke claude-test validation-test harness
