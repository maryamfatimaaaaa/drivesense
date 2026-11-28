"""One command to reproduce everything:  python -m scripts.run_all [--data surrogate|real --root PATH]"""
import subprocess
import sys

args = sys.argv[1:]
for mod in ["s01_build_windows", "s02_train_eval", "s03_eval_genai", "s04_vision", "s05_export_samples"]:
    extra = args if mod == "s01_build_windows" else (["--check"] if mod == "s04_vision" else [])
    print(f"\n===== {mod} =====", flush=True)
    subprocess.run([sys.executable, "-m", f"scripts.{mod}", *extra], check=True)
