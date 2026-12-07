set -e
set -x
python3 -m venv .venv # Make a virtual environment
source .venv/bin/activate # Activate virtual environment
pip3 install -e requirements.txt # Install dependencies
cd plip_model/plip && pip3 install . # Install PLIP model
