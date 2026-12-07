"""Optional Langfuse tracing for retrieval and generation.

Tracing is off by default. It turns on only when both `LANGFUSE_PUBLIC_KEY` and
`LANGFUSE_SECRET_KEY` are set in the environment (or in a `.env` file, which is loaded
here when `python-dotenv` is installed). With the keys unset, this module imports nothing
from langfuse and every decorator it returns is the function itself, so the default run
behaves exactly as before and nothing leaves the machine.

With the keys set, `retrieve.HybridRetriever.search` and `generate.Generator.answer` are
wrapped in Langfuse observations: one trace per question shows the retrieved chunks with
their reranker scores, the prompt sent to ALLaM, the answer, and the latency of each
stage.

    pip install -r requirements-observability.txt
    export LANGFUSE_PUBLIC_KEY=pk-lf-...
    export LANGFUSE_SECRET_KEY=sk-lf-...
    PYTHONPATH=src python src/ask.py "سؤالك هنا"
"""
import os

_REQUIRED = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")

try:  # only present with the observability extras installed
    from dotenv import load_dotenv
except ImportError:  # requirements.txt alone is enough for the offline run
    pass
else:
    load_dotenv()


def enabled():
    """True only when both Langfuse keys are present."""
    return all(os.environ.get(name) for name in _REQUIRED)


def _client():
    from langfuse import get_client

    return get_client()


def observe(name=None, as_type=None, capture_input=False, capture_output=False):
    """`langfuse.observe(...)`, or a decorator that hands the function back untouched.

    Input and output are not captured from the call itself: every traced function sets
    them explicitly with `update_span` or `update_generation`, which is what puts the
    retrieved passages and the rendered prompt in the trace rather than the raw
    arguments and return value.
    """
    if not enabled():

        def noop(fn):
            return fn

        return noop
    try:
        from langfuse import observe as langfuse_observe
    except ImportError as exc:  # keys set but the package is missing
        raise ImportError(
            "LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set but the langfuse package "
            "is not installed. Run: pip install -r requirements-observability.txt"
        ) from exc
    return langfuse_observe(
        name=name, as_type=as_type, capture_input=capture_input, capture_output=capture_output
    )


def update_span(**fields):
    """Attach input, output or metadata to the current observation. No-op when off."""
    if enabled():
        _client().update_current_span(**fields)


def update_generation(**fields):
    """Attach model, prompt, output and usage to the current generation. No-op when off."""
    if enabled():
        _client().update_current_generation(**fields)


def flush():
    """Send anything still buffered. No-op when tracing is off."""
    if enabled():
        _client().flush()
