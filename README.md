# Assignment 09: Real-Time Corporate Treasury Cash-Flow & FX Liquidity Forecaster

Concise 7-file full-stack Python implementation covering Units I–V (30-Mark Rubric).

## Files
- `treasury_engine.py`: Synthetic 15-subsidiary ERP data generator + Units I–V engines + CLI runner.
- `app.py`: Interactive Streamlit dashboard across all 5 units.
- `test_treasury.py`: Pytest unit & benchmark verification suite.
- `pyproject.toml`: Build configuration for packaging the `.whl` module (`python -m pip wheel . --no-deps -w dist`).
- `requirements.txt` & `.gitignore`: Dependency list and Git exclusions (prevents `.venv` bloat).

## Quickstart
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip wheel . --no-deps -w dist
python treasury_engine.py
python -m streamlit run app.py
```
