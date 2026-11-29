.PHONY: all data train evaluate report app test clean

PYTHON = python

all: data train evaluate report test

data:
	$(PYTHON) -m src.data

train:
	$(PYTHON) -m src.train

evaluate:
	$(PYTHON) -m src.evaluate

report:
	$(PYTHON) src/generate_pdf_report.py

app:
	streamlit run app.py

test:
	$(PYTHON) -m pytest tests/ -v

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
