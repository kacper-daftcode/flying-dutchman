"""Import exllamav3's quantizer + CUDA ext without executing the package
__init__ chain (which pulls attention/model deps not present in the serving
image). Same stub-module pattern as moe_w2_exl3.py ([J]'s v1 wiring), extended
to the modules.quant.exl3_lib path so only leaf modules run.

Returns (Q, ext): Q = exllamav3.modules.quant.exl3_lib.quantize module,
ext = compiled exllamav3_ext (JIT-built on first use; needs cusparse/cusolver
headers copied into the CUDA toolkit in the v024 image — see run_container.sh).
"""
import importlib
import os
import sys
import types

_CACHE = None


def load_exl3(repo: str | None = None):
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    repo = repo or os.environ.get("EXL3_REPO", "/exllamav3")
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ["PATH"]
    if repo not in sys.path:
        sys.path.insert(0, repo)
    pkg = os.path.join(repo, "exllamav3")
    for name, path in [
        ("exllamav3", pkg),
        ("exllamav3.modules", os.path.join(pkg, "modules")),
        ("exllamav3.modules.quant", os.path.join(pkg, "modules", "quant")),
        ("exllamav3.modules.quant.exl3_lib",
         os.path.join(pkg, "modules", "quant", "exl3_lib")),
    ]:
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [path]
            m.__package__ = name
            sys.modules[name] = m
    ext = importlib.import_module("exllamav3.ext").exllamav3_ext
    Q = importlib.import_module("exllamav3.modules.quant.exl3_lib.quantize")
    _CACHE = (Q, ext)
    return _CACHE


if __name__ == "__main__":
    Q, ext = load_exl3()
    print("exllamav3 ext loaded OK:", ext.__name__ if hasattr(ext, "__name__") else ext)
    print("quantize module:", Q.__file__)
