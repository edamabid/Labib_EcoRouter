# Sous Windows, l'interpréteur est dans .venv/Scripts
PYTHON := $(abspath $(firstword $(wildcard .venv/Scripts/python.exe) .venv/bin/python))
FRONTEND_PORT ?= 5500
DEMO ?= 0

.PHONY: clustering train run test

clustering:
	"$(PYTHON)" -m src.clustering

train:
	"$(PYTHON)" labib_backend/train.py

run:
	"$(PYTHON)" run.py --frontend-port "$(FRONTEND_PORT)" $(if $(filter 1,$(DEMO)),--demo)

test:
	"$(PYTHON)" -m pytest -q labib_backend/tests
