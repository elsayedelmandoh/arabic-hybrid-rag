"""Model-free test setup.

src/ingest.py, src/retrieve.py and src/generate.py import heavy ML
libraries at module level. The logic under test (normalization, chunking,
RRF fusion, the abstention gate) needs none of them, so stub those modules
before importing src/ and keep CI free of model downloads.
"""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _stub(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules.setdefault(name, module)
    return module


class _Unused:
    def __init__(self, *args, **kwargs):
        raise AssertionError("model classes must not load in unit tests")


_stub("sentence_transformers", SentenceTransformer=_Unused, CrossEncoder=_Unused)
_stub("torch", float16="float16")
_stub(
    "transformers",
    AutoTokenizer=_Unused,
    AutoModelForCausalLM=_Unused,
    BitsAndBytesConfig=_Unused,
)
