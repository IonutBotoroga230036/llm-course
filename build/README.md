# Build scripts

The lesson notebooks are generated from these Python files, so edits stay in one place.

- `l1.py` to `l6.py`: lesson text, code, homework stubs, solutions and checks
- `build.py`: writes `lessons/*.ipynb` and `solutions/*.ipynb`

Rebuild everything (this clears notebook outputs, so run the notebooks afterwards):

    pip install nbformat
    python build/build.py

Rebuild one lesson only (PowerShell): `$env:ONLY="l5"; python build/build.py`
