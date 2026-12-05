run:
	python -m yubi_val.cli run --config configs/default.yaml --seed 42

test:
	pytest -q tests/

docker-run:
	docker build -t yubi-p2 . && docker run --rm yubi-p2
