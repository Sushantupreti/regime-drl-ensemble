# Convenience targets for building the paper and running experiments.

.PHONY: all paper clean reproduce-djia reproduce-spx install test

all: paper

install:
	python3 -m pip install -r requirements.txt

paper:
	cd paper && tectonic main.tex
	@echo "Paper built: paper/main.pdf"

reproduce-djia:
	python -m code.experiments.run_all --config configs/djia.yaml

reproduce-spx:
	python -m code.experiments.run_all --config configs/spx.yaml

smoke:
	python -m code.experiments.run_all --config configs/djia.yaml --fast

clean:
	rm -f paper/main.pdf paper/main.aux paper/main.bbl paper/main.blg paper/main.log paper/main.out
	rm -rf results/

test:
	python -m pytest code/ -v
