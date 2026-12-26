.PHONY: install fetch data train figures notebook test app all

install:
	pip install -e ".[dev]"

fetch:           ## latest resale register from data.gov.sg (needs internet)
	python -m hdb_resale.fetch

data:            ## raw CSVs -> data/processed
	python -m hdb_resale.ingest

train:           ## data + backtest + school premium + final model
	python -m hdb_resale.train

figures:
	python -m hdb_resale.figures

notebook:
	jupytext --to ipynb --execute notebooks/findings.py

test:
	pytest -q

app:
	streamlit run app/streamlit_app.py

all: train figures notebook test
