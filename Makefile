PY ?= python3

.PHONY: run test docker quick

# One command: runs the full benchmark end-to-end on sample data (~15 s, limit is 3 min)
run:
	PYTHONPATH=src $(PY) -m mm benchmark

quick:
	PYTHONPATH=src $(PY) -m mm benchmark --quick

test:
	PYTHONPATH=src $(PY) -m unittest discover -s tests -t . -v

# Same thing inside the pinned container
docker:
	docker build -t yubi-mm . && docker run --rm yubi-mm
