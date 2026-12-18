from pathlib import Path
import subprocess, sys

R = Path(__file__).resolve().parent
for f in [
    "RESEARCH-WAVE-2/Services/replicate_kroth.py",
    "RESEARCH-WAVE-3/Services/paired_and_margins.py",
    "DRAFT-WAVE-2/analysis/influence_check.py",
    "RESEARCH-WAVE-3/Allocation-mechanism/province_sensitivity.py",
]:
    print("Running", f, flush=True)
    subprocess.run([sys.executable, str(R / f)], check=True, cwd=R)
