# Convenience targets (macOS/Linux). On Windows, run the same commands directly:
#   .venv\Scripts\python scripts\run_all.py --quick
PY ?= python

.PHONY: test quick full site

test:
	$(PY) -m pytest -q
	node site/tests/validate.mjs

quick:
	$(PY) scripts/run_all.py --quick

full:
	$(PY) scripts/run_all.py

site:
	$(PY) scripts/export_site_data.py
	node site/tests/validate.mjs
	$(PY) scripts/build_site.py
