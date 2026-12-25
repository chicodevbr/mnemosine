"""Quantização INT8 weight-only do zero para inferência leve (CPU/Mac e GPU)."""

from mnemosine.quant.int8 import (
    INT8_QUANT_FORMAT,
    Int8Embedding,
    Int8Linear,
    cpu_supports_avx2,
    dequantize_tensor_int8,
    load_int8_checkpoint,
    model_memory_bytes,
    optimize_for_cpu_inference,
    prepare_int8_skeleton,
    quantize_model_int8,
    quantize_tensor_int8,
    save_int8_checkpoint,
    select_cpu_quant_engine,
)

__all__ = [
    "INT8_QUANT_FORMAT",
    "Int8Linear",
    "Int8Embedding",
    "cpu_supports_avx2",
    "select_cpu_quant_engine",
    "optimize_for_cpu_inference",
    "quantize_tensor_int8",
    "dequantize_tensor_int8",
    "prepare_int8_skeleton",
    "quantize_model_int8",
    "model_memory_bytes",
    "save_int8_checkpoint",
    "load_int8_checkpoint",
]
