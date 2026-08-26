.PHONY: inference docker-build docker-run

inference:
	uv run fastapi dev src/dhcc_api/app.py

docker-build:
	docker build -f docker/Dockerfile -t dhcc-inference .

docker-run:
	docker run --rm -p 8000:8000 dhcc-inference
