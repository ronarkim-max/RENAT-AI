import py_compile
from pathlib import Path


def test_every_genesis_module_compiles():
    for p in Path("genesis").glob("*.py"):
        py_compile.compile(str(p), doraise=True)
