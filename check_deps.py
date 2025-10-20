"""Quick dependency checker. Run inside your virtualenv.
Usage: python check_deps.py
"""
import importlib
dependencies = ["pandas","numpy","sklearn","joblib","streamlit"]

def check(pkg):
    try:
        m = importlib.import_module(pkg)
        ver = getattr(m, '__version__', 'unknown')
        print(f"{pkg}: OK (version={ver})")
    except Exception as e:
        print(f"{pkg}: MISSING or ERROR -> {e}")

if __name__ == '__main__':
    for pkg in dependencies:
        check(pkg)
