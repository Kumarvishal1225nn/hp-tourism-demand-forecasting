"""Regenerate data and execute the 14-section notebook."""
import os
import subprocess
import sys
from pathlib import Path

project_dir = Path(__file__).resolve().parent
src_dir = project_dir / "src"
venv_python = project_dir / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
python = str(venv_python) if venv_python.is_file() else sys.executable

for s in ["generate_dataset.py", "build_notebook.py"]:
    print(">>>", s)
    subprocess.run([python, s], check=True, cwd=src_dir)
