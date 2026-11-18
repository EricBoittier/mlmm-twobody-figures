PY ?= python
.PHONY: all figures smoke clean
all figures:
	$(PY) reproduce_all.py
smoke:
	$(PY) tests/smoke_test.py
clean:
	rm -rf out out_smoke
