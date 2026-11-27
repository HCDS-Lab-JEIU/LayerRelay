"""Out-of-core inference with reusable weight slots."""
from .streaming import StreamingModel, write_layer

__all__ = ["StreamingModel", "write_layer"]
