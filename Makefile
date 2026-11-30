# OpenChamber for this repository.
#
#   make install   venv + harness (dev and ledger extras)
#   make start     private server at http://127.0.0.1:4747
#   make stop      idle evaluation, then SIGTERM that server
#   make status    pid, URL, and whether that process is alive
#
# JOROBOT_HOST and JOROBOT_PORT choose the bind address.
# JOROBOT_MODEL selects the backend the shutdown evaluation uses.
# Unset (or fake) evaluates with the fake backend.

.DEFAULT_GOAL := help

ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
PYTHON ?= python3
PY := $(ROOT)/.venv/bin/python

JOROBOT_HOST ?= 127.0.0.1
JOROBOT_PORT ?= 4747
export JOROBOT_HOST
export JOROBOT_PORT

.PHONY: help install start stop status

help:
	@echo "make install   venv + harness (dev, ledger extras)"
	@echo "make start     OpenChamber at http://$(JOROBOT_HOST):$(JOROBOT_PORT)"
	@echo "make stop      idle evaluation, then shut that server down"
	@echo "make status    pid and URL of the server make start launched"

install:
	@command -v opencode >/dev/null || { echo "OpenCode CLI not found on PATH. Install it from https://opencode.ai and rerun make install."; exit 1; }
	$(PYTHON) -m venv $(ROOT)/.venv
	cd $(ROOT) && $(PY) -m pip install -U pip
	cd $(ROOT) && $(PY) -m pip install -e '.[dev,ledger]'
	@echo "Installed. Start the app with: make start"
	@echo "Local weight edits: $(PY) -m pip install -e '.[local]'"

start stop status:
	$(PY) $(ROOT)/scripts/appctl.py $@
