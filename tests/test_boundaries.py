import subprocess
import sys


def test_the_core_never_imports_the_monitor():
    code = (
        "import sys, protonous\n"
        "loaded = [m for m in sys.modules if m.startswith('protonous.monitor')]\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
