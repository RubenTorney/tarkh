#!/usr/bin/env python3
"""Rebuild Inkling's attention projections and vocabulary head from BF16 in Q4_0 or Q3_K."""

import argparse
import ctypes
import hashlib
from pathlib import Path
import os
import re
import struct
import tempfile

from gguf import GGML_QUANT_SIZES, GGMLQuantizationType, GGUFEndian, GGUFReader, GGUFValueType


PROJECTION = re.compile(r"blk\.\d+\.attn_(q|k|v|output|gate|rel)\.weight")
TEXT_CHANNEL = (
    "{%- if add_generation_prompt and reasoning_effort is defined "
    "and reasoning_effort in ['none', 0, 0.0] and not tools -%}"
    "{{- '<|message_model|><|content_text|>' -}}{%- endif -%}"
)
DENSE_TYPES = {'q4_0': GGMLQuantizationType.Q4_0, 'q3_k': GGMLQuantizationType.Q3_K}


def model_metadata(reader):
    fields = list(reader.fields.values())
    end = reader.tensors[0].field.offset
    result = {}
    for field, following in zip(fields, [*fields[1:], None], strict=True):
        if field.name.startswith(("tokenizer.", "inkling2.")) or field.name == "general.architecture":
            stop = following.offset if following else end
            result[field.name] = hashlib.sha256(reader.data[field.offset:stop]).digest()
    return result


def quantizer(library_path, dense_type):
    library = ctypes.CDLL(str(library_path.resolve()))
    pointer = ctypes.c_void_p
    count = ctypes.c_int64
    library.ggml_type_name.argtypes = [ctypes.c_int]
    library.ggml_type_name.restype = ctypes.c_char_p
    if library.ggml_type_name(dense_type).decode().lower() != dense_type.name.lower():
        raise ValueError("ggml library does not match the requested tensor type")
    library.ggml_bf16_to_fp32_row.argtypes = [pointer, pointer, count]
    library.ggml_bf16_to_fp32_row.restype = None
    library.ggml_quantize_chunk.argtypes = [ctypes.c_int, pointer, pointer, count, count, count, pointer]
    library.ggml_quantize_chunk.restype = ctypes.c_size_t
    return library


def quantized_rows(library, tensor, dense_type):
    block_size, packed_size = GGML_QUANT_SIZES[dense_type]
    width, rows = map(int, tensor.shape)
    row_bytes = width // block_size * packed_size
    batch = 256
    floats = ctypes.create_string_buffer(batch * width * 4)
    packed = ctypes.create_string_buffer(batch * row_bytes)
    raw = memoryview(tensor.data).cast("B")
    for start in range(0, rows, batch):
        n_rows = min(batch, rows - start)
        source = bytes(raw[start * width * 2:(start + n_rows) * width * 2])
        library.ggml_bf16_to_fp32_row(source, floats, n_rows * width)
        count = library.ggml_quantize_chunk(dense_type, floats, packed, 0, n_rows, width, None)
        if count != n_rows * row_bytes:
            raise ValueError(f"Invalid quantized size for {tensor.name}")
        yield packed.raw[:count]


def build(base_path, donor_path, library_path, output_path, active_experts=None, direct_text=False,
          dense_type=GGMLQuantizationType.Q4_0):
    block_size, packed_size = GGML_QUANT_SIZES[dense_type]
    if output_path.exists():
        raise FileExistsError(output_path)
    base, donor = GGUFReader(base_path), GGUFReader(donor_path)
    if (
        base.endianess != GGUFEndian.LITTLE
        or donor.endianess != GGUFEndian.LITTLE
        or base.fields["general.architecture"].contents() != "inkling2"
    ):
        raise ValueError("Expected local little-endian Inkling GGUFs")
    if model_metadata(base) != model_metadata(donor):
        raise ValueError("Architecture or tokenizer metadata differ")
    donors = {tensor.name: tensor for tensor in donor.tensors}
    if donors.keys() != {tensor.name for tensor in base.tensors}:
        raise ValueError("Tensor inventories differ")

    library = quantizer(library_path, dense_type)
    header = bytearray(base.data[:base.tensors[0].field.offset])
    if active_experts is not None:
        field = base.fields["inkling2.expert_used_count"]
        if field.types != [GGUFValueType.UINT32] or not 1 <= active_experts <= field.contents():
            raise ValueError("Expected a scalar routing count between one and the original top-k")
        value_offset = field.offset + sum(part.nbytes for part in field.parts[:-1])
        struct.pack_into("<I", header, value_offset, active_experts)
    if direct_text:
        field = base.fields["tokenizer.chat_template"]
        if field.types != [GGUFValueType.STRING]:
            raise ValueError("Expected the original Inkling chat template")
        original = field.contents()
        if "emit_thinking_effort()" not in original or TEXT_CHANNEL in original:
            raise ValueError("Unsupported Inkling chat template")
        previous = original.encode("utf-8")
        text = (original.rstrip() + "\n" + TEXT_CHANNEL).encode("utf-8")
        # A GGUF string is its byte length followed by the UTF-8 payload.
        offset = field.offset + sum(part.nbytes for part in field.parts[:-2])
        end = offset + 8 + len(previous)
        if header[offset:end] != struct.pack("<Q", len(previous)) + previous:
            raise ValueError("Unexpected chat template layout")
        header[offset:end] = struct.pack("<Q", len(text)) + text
    positions = []
    offset = 0
    for tensor in base.tensors:
        source = donors[tensor.name]
        shape = tuple(map(int, tensor.shape))
        if shape != tuple(map(int, source.shape)):
            raise ValueError(f"Shape mismatch for {tensor.name}")
        changed = tensor.name == "output.weight" or PROJECTION.fullmatch(tensor.name) is not None
        if changed:
            if len(shape) != 2 or shape[0] % block_size or source.tensor_type != GGMLQuantizationType.BF16:
                raise ValueError(f"Expected a BF16 matrix aligned to {dense_type.name} blocks for {tensor.name}")
            size = tensor.n_elements // block_size * packed_size
        else:
            size = tensor.n_bytes
        offset += (-offset) % base.alignment
        name = tensor.name.encode("utf-8")
        header.extend(struct.pack("<Q", len(name)) + name)
        tensor_type = dense_type if changed else tensor.tensor_type
        header.extend(struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, tensor_type, offset))
        positions.append((tensor, source if changed else None, offset))
        offset += int(size)
    header.extend(bytes((-len(header)) % base.alignment))

    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=output_path.parent, prefix=output_path.name + ".") as pending:
        def write(data):
            pending.write(data)
            digest.update(data)

        write(header)
        for tensor, source, offset in positions:
            write(bytes(len(header) + offset - pending.tell()))
            if source is None:
                write(memoryview(tensor.data).cast("B"))
            else:
                for rows in quantized_rows(library, source, dense_type):
                    write(rows)
        pending.flush()
        os.fsync(pending.fileno())
        os.link(pending.name, output_path)
    print(f"{output_path} ({output_path.stat().st_size} bytes) SHA256 {digest.hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Inkling‑2‑Mini Q2 GGUF")
    parser.add_argument("donor", type=Path, help="Inkling‑2‑Mini GGUF with BF16 attention and head")
    parser.add_argument("ggml", type=Path, help="Matching libggml-base shared library")
    parser.add_argument("output", type=Path, help="New GGUF path")
    parser.add_argument("--active-experts", type=int, help="Experts selected per token in each layer")
    parser.add_argument("--direct-text", action="store_true",
                        help="Prefill the Inkling text channel for zero-effort chat without tools")
    parser.add_argument("--dense-type", choices=DENSE_TYPES, default="q4_0",
                        help="Type for the attention projections and vocabulary head")
    args = parser.parse_args()
    build(args.base, args.donor, args.ggml, args.output, args.active_experts, args.direct_text,
          DENSE_TYPES[args.dense_type])
