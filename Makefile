.PHONY: run build test serve bench
IMAGE := yubi-bondengine

build:
	docker build -t $(IMAGE) .

run: build
	docker run --rm $(IMAGE)

test: build
	docker run --rm $(IMAGE) python -m pytest -q -p no:cacheprovider

serve: build
	docker run --rm -p 127.0.0.1:8000:8000 $(IMAGE) python -m bondengine serve --host 0.0.0.0

bench: build
	docker run --rm $(IMAGE) python benchmarks/run.py
