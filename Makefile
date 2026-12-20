PYTHON ?= python3
NPM ?= npm

.PHONY: test check dsh release-check

test:
	$(PYTHON) -m unittest discover -s tests

check: test
	ruff check sievol tests tools
	ruff format --check sievol tests tools

# local/dsh is the disposable replay runtime. User sessions live outside it.
dsh:
	mkdir -p local/dsh
	cp tools/dsh/package.json tools/dsh/package-lock.json local/dsh/
	$(NPM) ci --prefix local/dsh --ignore-scripts --no-audit --no-fund

release-check:
	$(PYTHON) tools/check_release.py
