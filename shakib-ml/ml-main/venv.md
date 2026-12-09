linux:
python3 -m venv .venv
source .venv/bin/activate

windows:
python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install numpy scipy pandas matplotlib scikit-learn