PY ?= python
.PHONY: all figures v1 smoke clean
all figures:
	$(PY) reproduce_all.py
v1:	# only the manuscript-v1 figures (out/*_v1.pdf)
	for f in make_fig01_pbc_validation_v1 make_fig02_data_v1 make_fig03_holes_v1 make_figS_ncut_v1; do MPLBACKEND=Agg $(PY) scripts/$$f.py || exit 1; done
smoke:
	$(PY) tests/smoke_test.py
clean:
	rm -rf out out_smoke
