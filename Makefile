PYTHON ?= python3
EMBEDDINGS_DIR ?= outputs/embeddings

.PHONY: demo eval eval-legacy diagnostics hybrid-ranker failure-cases validate-export test test-v2 protocols-v2

.PHONY: install summary notebook notebook-research research-summary validate-v2

install:
	$(PYTHON) -m pip install -e '.[research,demo,notebook,dev]'

summary:
	$(PYTHON) scripts/summarize_validation.py

notebook:
	MPLCONFIGDIR=/tmp/olfactory2vec-matplotlib IPYTHONDIR=/tmp/olfactory2vec-ipython $(PYTHON) scripts/execute_notebook.py notebooks/01_retrieval_study.ipynb

notebook-research:
	MPLCONFIGDIR=/tmp/olfactory2vec-matplotlib IPYTHONDIR=/tmp/olfactory2vec-ipython $(PYTHON) scripts/execute_notebook.py notebooks/02_model_search.ipynb

research-summary:
	$(PYTHON) scripts/summarize_research_campaign.py --registry reports/research_20260906/model_registry.json

# Re-run only admissible references, in a separate directory from saved evidence.
validate-v2:
	$(PYTHON) scripts/run_scientific_reset.py --protocol inductive --system metadata_composite --system tfidf_notes --output-root outputs/experiments/academic_reference_check

demo:
	$(PYTHON) -m streamlit run demo/app.py

eval: validate-v2

eval-legacy:
	$(PYTHON) -m olfactory2vec.evaluation.eval_embeddings --embeddings-dir $(EMBEDDINGS_DIR) --output outputs/evaluation/research_eval.json

diagnostics:
	$(PYTHON) -m olfactory2vec.evaluation.diagnose_embeddings --embeddings-dir $(EMBEDDINGS_DIR) --output-dir outputs/evaluation/diagnostics

hybrid-ranker:
	$(PYTHON) -m olfactory2vec.evaluation.train_hybrid_ranker --embeddings-dir $(EMBEDDINGS_DIR) --output-dir outputs/evaluation/hybrid_ranker

failure-cases:
	$(PYTHON) -m olfactory2vec.evaluation.mine_failure_cases --embeddings-dir $(EMBEDDINGS_DIR) --output outputs/evaluation/failure_cases.md

validate-export:
	$(PYTHON) -m olfactory2vec.export.validate_export --embeddings-dir $(EMBEDDINGS_DIR)

test:
	$(PYTHON) -m pytest -q

test-v2:
	$(PYTHON) -m pytest -q tests/test_stable_export_contract.py tests/test_scientific_reset_provenance.py tests/test_scientific_reset_protocol.py tests/test_scientific_reset_audit.py

protocols-v2:
	$(PYTHON) scripts/build_scientific_reset_protocols.py --config configs/scientific_reset_v2.yaml --metadata $(EMBEDDINGS_DIR)/perfume_metadata.csv --relations-dir outputs/splits --output-root outputs/protocols/scientific_reset_v2
