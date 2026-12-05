.PHONY: run build test
IMAGE := yubi-bondengine

build:
	docker build -t $(IMAGE) .

run: build
	docker run --rm $(IMAGE)

test: build
	docker run --rm $(IMAGE) python -m pytest -q -p no:cacheprovider
