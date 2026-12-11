# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os

import numpy as np
import pytest
from tensorflow.lite.python import schema_py_generated as schema_fb
from tensorflow.lite.tools import flatbuffer_utils as fb_utils

import openvino as ov

_TENSOR_TYPES = {
    np.float32: schema_fb.TensorType.FLOAT32,
    np.float16: schema_fb.TensorType.FLOAT16,
    np.int32: schema_fb.TensorType.INT32,
    np.int64: schema_fb.TensorType.INT64,
    np.int8: schema_fb.TensorType.INT8,
    np.bool_: schema_fb.TensorType.BOOL,
}

test_params = [
    # operand shape, update shape, start indices
    {'shape': [10], 'update_shape': [4], 'start': [3]},
    {'shape': [5, 6], 'update_shape': [2, 3], 'start': [1, 2]},
    {'shape': [3, 4, 5], 'update_shape': [1, 2, 5], 'start': [2, 1, 0]},
    # Update spanning all axes but one (size 1 there), written at a runtime position
    {'shape': [1, 4, 64, 16], 'update_shape': [1, 4, 1, 16], 'start': [0, 0, 37, 0]},
    {'shape': [2, 3, 4, 5, 6], 'update_shape': [1, 2, 2, 3, 6], 'start': [1, 0, 2, 1, 0]},
    # Out-of-range starts are clamped so the update window stays inside the operand
    {'shape': [5, 6], 'update_shape': [2, 3], 'start': [-3, -1]},
    {'shape': [5, 6], 'update_shape': [2, 3], 'start': [9, 100]},
    {'shape': [3, 4], 'update_shape': [3, 4], 'start': [1, 1]},
]


def build_dynamic_update_slice_model(shape, update_shape, start, dtype, index_dtype, const_start):
    """Build a TFLite model with a single DYNAMIC_UPDATE_SLICE op.

    Inputs: operand, update and (unless const_start) the start indices.
    """
    start = np.asarray(start, dtype=index_dtype)
    model = schema_fb.ModelT()
    model.version = 3
    model.description = "DYNAMIC_UPDATE_SLICE test model"

    model.buffers = [schema_fb.BufferT() for _ in range(5)]
    if const_start:
        model.buffers[3].data = list(start.tobytes())

    opcode = schema_fb.OperatorCodeT()
    opcode.builtinCode = schema_fb.BuiltinOperator.DYNAMIC_UPDATE_SLICE
    opcode.deprecatedBuiltinCode = schema_fb.BuiltinOperator.PLACEHOLDER_FOR_GREATER_OP_CODES
    opcode.version = 1
    model.operatorCodes = [opcode]

    def make_tensor(name, tensor_shape, tensor_dtype, buffer):
        tensor = schema_fb.TensorT()
        tensor.shape = list(tensor_shape)
        tensor.type = _TENSOR_TYPES[tensor_dtype]
        tensor.buffer = buffer
        tensor.name = name
        return tensor

    op = schema_fb.OperatorT()
    op.opcodeIndex = 0
    op.inputs = [0, 1, 2]
    op.outputs = [3]

    subgraph = schema_fb.SubGraphT()
    subgraph.tensors = [
        make_tensor(b"Operand", shape, dtype, 1),
        make_tensor(b"Update", update_shape, dtype, 2),
        make_tensor(b"StartIndices", [len(shape)], index_dtype, 3),
        make_tensor(b"DynamicUpdateSlice", shape, dtype, 4),
    ]
    subgraph.inputs = [0, 1] if const_start else [0, 1, 2]
    subgraph.outputs = [3]
    subgraph.operators = [op]
    subgraph.name = b"main"
    model.subgraphs = [subgraph]
    return model


def dynamic_update_slice_reference(operand, update, start):
    """NumPy port of the TFLite kernel, including start index clamping."""
    max_start = np.array(operand.shape) - np.array(update.shape)
    start = np.minimum(np.maximum(np.asarray(start, dtype=np.int64), 0), max_start)
    result = operand.copy()
    result[tuple(slice(s, s + n) for s, n in zip(start, update.shape))] = update
    return result


def _random(rng, shape, dtype):
    if dtype == np.bool_:
        return rng.random(shape) < 0.5
    if np.issubdtype(dtype, np.integer):
        return rng.integers(-9, 9, shape).astype(dtype)
    return rng.normal(size=shape).astype(dtype)


class TestTFLiteDynamicUpdateSlice:
    def _run(self, params, ie_device, precision, temp_dir, dtype=np.float32, index_dtype=np.int32,
             const_start=False):
        shape, update_shape, start = params['shape'], params['update_shape'], params['start']
        model_obj = build_dynamic_update_slice_model(shape, update_shape, start, dtype, index_dtype,
                                                     const_start)
        model_path = os.path.join(temp_dir, 'dynamic_update_slice.tflite')
        fb_utils.write_model(model_obj, model_path)

        core = ov.Core()
        ov_model = core.read_model(model_path)
        op_types = [op.get_type_name() for op in ov_model.get_ordered_ops()]
        if list(update_shape) != list(shape):
            assert "ScatterNDUpdate" in op_types, f"Expected ScatterNDUpdate in translated model, got: {op_types}"

        config = {}
        if ie_device == 'GPU' and precision == 'FP32':
            config = {'INFERENCE_PRECISION_HINT': 'f32'}
        compiled_model = core.compile_model(ov_model, ie_device, config)

        rng = np.random.default_rng(42)
        operand = _random(rng, shape, dtype)
        update = _random(rng, update_shape, dtype)
        inputs = [operand, update] + ([] if const_start else [np.asarray(start, dtype=index_dtype)])
        ov_output = compiled_model(inputs)[compiled_model.output(0)]

        expected = dynamic_update_slice_reference(operand, update, start)
        # A pure data-movement op: results must match exactly.
        assert np.array_equal(ov_output, expected), (
            f"DYNAMIC_UPDATE_SLICE mismatch, max diff: "
            f"{np.max(np.abs(ov_output.astype(np.float64) - expected.astype(np.float64)))}"
        )

    @pytest.mark.parametrize("params", test_params)
    @pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_dynamic_update_slice(self, params, index_dtype, ie_device, precision, temp_dir):
        self._run(params, ie_device, precision, temp_dir, index_dtype=index_dtype)

    @pytest.mark.parametrize("params", test_params)
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_dynamic_update_slice_const_start(self, params, ie_device, precision, temp_dir):
        self._run(params, ie_device, precision, temp_dir, const_start=True)

    @pytest.mark.parametrize("dtype", [np.float16, np.int32, np.int8, np.bool_])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_dynamic_update_slice_dtypes(self, dtype, ie_device, precision, temp_dir):
        self._run({'shape': [4, 6], 'update_shape': [2, 2], 'start': [1, 3]}, ie_device, precision, temp_dir,
                  dtype=dtype)
