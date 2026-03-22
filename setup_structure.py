"""
setup_structure.py
──────────────────
Run this ONCE from inside your project folder (the folder that has all
the .py files sitting loose).

    cd /path/to/your/files/folder
    python setup_structure.py

What it does:
  1. Creates the correct sub-folders  (src/, app/, data/, models/)
  2. Moves every .py source file into src/
  3. Moves dashboard.py into app/
  4. Moves logs.csv into data/
  5. Moves *.pkl / metrics.json into models/
  6. Patches import paths in dashboard.py so it can find src/
  7. Prints the final structure and the exact command to launch
"""

import os, shutil, pathlib

HERE = pathlib.Path(__file__).parent   # wherever this script lives

# ── 1. Create folders ─────────────────────────────────────────────────────────
for folder in ["src", "app", "data", "models"]:
    (HERE / folder).mkdir(exist_ok=True)
    print(f"✅  Created folder: {folder}/")

# ── 2. File routing table ─────────────────────────────────────────────────────
SRC_FILES = [
    "generate_data.py",
    "preprocess.py",
    "train.py",
    "detect.py",
    "summarize.py",
    "features.py",
    "ingest.py",
]

APP_FILES    = ["dashboard.py"]
DATA_FILES   = ["logs.csv"]
MODEL_FILES  = ["scaler.pkl", "rf_model.pkl", "nn_model.pkl",
                "tf_model.keras", "metrics.json"]
ROOT_FILES   = ["run_pipeline.py", "requirements.txt", "README.md", ".gitignore"]

def move(filename, dest_folder):
    src  = HERE / filename
    dest = HERE / dest_folder / filename
    if src.exists() and not dest.exists():
        shutil.move(str(src), str(dest))
        print(f"  moved  {filename}  →  {dest_folder}/")
    elif dest.exists():
        print(f"  (already in place) {dest_folder}/{filename}")
    else:
        print(f"  (not found, skipping) {filename}")

print("\n── Moving source modules → src/ ─────────────────────────────────────")
for f in SRC_FILES:
    move(f, "src")

print("\n── Moving dashboard     → app/ ──────────────────────────────────────")
for f in APP_FILES:
    move(f, "app")

print("\n── Moving data files    → data/ ─────────────────────────────────────")
for f in DATA_FILES:
    move(f, "data")

print("\n── Moving model files   → models/ ───────────────────────────────────")
for f in MODEL_FILES:
    move(f, "models")

# ── 3. Patch app/dashboard.py so it can import from src/ ─────────────────────
dash = HERE / "app" / "dashboard.py"
if dash.exists():
    content = dash.read_text()
    patch = (
        "import os, sys\n"
        "sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))\n"
    )
    if "sys.path.insert" not in content:
        content = patch + content
        dash.write_text(content)
        print("\n✅  Patched app/dashboard.py with correct sys.path")
    else:
        print("\n✅  app/dashboard.py already has sys.path patch")

# ── 4. Print final structure ──────────────────────────────────────────────────
print("\n── Final structure ──────────────────────────────────────────────────")
for path in sorted(HERE.rglob("*")):
    if ".pyc" in str(path) or "__pycache__" in str(path):
        continue
    rel = path.relative_to(HERE)
    indent = "  " * (len(rel.parts) - 1)
    icon = "📁" if path.is_dir() else "📄"
    print(f"  {indent}{icon} {rel}")

print("""
────────────────────────────────────────────────────────────
✅  Done! Now run:

    # Step 1 — train the models (only needed once)
    python src/train.py

    # Step 2 — launch the dashboard
    streamlit run app/dashboard.py
────────────────────────────────────────────────────────────
""")