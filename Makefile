.PHONY: venv install train run clean

# Create Python virtualenv
venv:
	python -m venv .venv

# Install dependencies into the venv
install: venv
	. .venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt

# Train the dog/cat classifier
train:
	. .venv/bin/activate && python train.py

split:
	. .venv/bin/activate && python split.py

check:
	. .venv/bin/activate && python check.py
# Run the FastAPI inference service
run:
	. .venv/bin/activate && uvicorn service:app --reload --port 9000

# Clean venv and any cached stuff
clean:
	rm -rf .venv __pycache__ */__pycache__

