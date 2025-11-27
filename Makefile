.PHONY: venv install train split check run clean

# Python executable from venv
VENV_PYTHON = .venv/bin/python
VENV_PIP = .venv/bin/pip
VENV_UVICORN = .venv/bin/uvicorn

# Create Python virtualenv
venv:
	python -m venv .venv

# Install dependencies into the venv
install: venv
	$(VENV_PIP) install --upgrade pip
	$(VENV_PIP) install -r requirements.txt

# Train the dog/cat classifier
train:
	$(VENV_PYTHON) train.py

split:
	$(VENV_PYTHON) split.py

check:
	$(VENV_PYTHON) check.py

# Run the FastAPI inference service
run:
	$(VENV_UVICORN) service:app --reload --port 9000

# Clean venv and any cached stuff
clean:
	rm -rf .venv __pycache__ */__pycache__
