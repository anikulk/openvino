# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os

import numpy as np
import pytest
from tensorflow.lite.python import schema_py_generated as schema_fb
from tensorflow.lite.tools import flatbuffer_utils as fb_utils

import openvino as ov

_FLOAT32 = schema_fb.TensorType.FLOAT32
_BFLOAT16 = schema_fb.TensorType.BFLOAT16


def to_bf16_bits(values):
    """Rounds f32 values to bf16 (round to nearest even, NaN kept quiet) and returns the 16-bit patterns."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32).astype(np.uint64)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    nan = np.isnan(np.asarray(values, dtype=np.float32))
    rounded[nan] = (bits[nan] >> 16) | 0x40
    return rounded.astype(np.uint16)


def from_bf16_bits(bits):
    return (np.asarray(bits, dtype=np.uint32) << 16).view(np.float32)


def round_to_bf16(values):
    return from_bf16_bits(to_bf16_bits(values))


def assert_bf16_result(got, expected, exact):
    """Exact (including the sign of zero) when the device executes bf16. Devices without bf16 execution may compute
    bf16 parts at a different precision (e.g. f32 on GPU and on CPUs without bf16 support, f16 on NPU), so they are
    compared within bf16 precision on the values that are finite in bf16."""
    if exact:
        np.testing.assert_array_equal(got, expected)
        np.testing.assert_array_equal(np.signbit(got), np.signbit(expected))
    else:
        finite = np.isfinite(expected)
        np.testing.assert_allclose(got[finite], expected[finite], rtol=1e-2, atol=1e-3)


def build_model(tensors, operators, inputs, outputs):
    """Build a single-subgraph TFLite model.

    tensors: list of (name, shape, tensor_type, data bytes or None); operators: list of
    (builtin operator, options type, options, input tensor indices, output tensor indices).
    """
    model = schema_fb.ModelT()
    model.version = 3
    model.description = "bf16 test model"
    model.buffers = [schema_fb.BufferT()]
    model.operatorCodes = []
    opcode_index = {}
    subgraph = schema_fb.SubGraphT()
    subgraph.tensors = []
    for name, shape, tensor_type, data in tensors:
        buffer = schema_fb.BufferT()
        if data is not None:
            buffer.data = list(data)
        model.buffers.append(buffer)
        tensor = schema_fb.TensorT()
        tensor.name = name
        tensor.shape = list(shape)
        tensor.type = tensor_type
        tensor.buffer = len(model.buffers) - 1
        subgraph.tensors.append(tensor)
    subgraph.operators = []
    for builtin, options_type, options, op_inputs, op_outputs in operators:
        if builtin not in opcode_index:
            opcode = schema_fb.OperatorCodeT()
            opcode.builtinCode = builtin
            opcode.deprecatedBuiltinCode = min(builtin, schema_fb.BuiltinOperator.PLACEHOLDER_FOR_GREATER_OP_CODES)
            opcode.version = 1
            opcode_index[builtin] = len(model.operatorCodes)
            model.operatorCodes.append(opcode)
        op = schema_fb.OperatorT()
        op.opcodeIndex = opcode_index[builtin]
        op.inputs = list(op_inputs)
        op.outputs = list(op_outputs)
        if options is not None:
            op.builtinOptionsType = options_type
            op.builtinOptions = options
        subgraph.operators.append(op)
    subgraph.inputs = list(inputs)
    subgraph.outputs = list(outputs)
    subgraph.name = b"main"
    model.subgraphs = [subgraph]
    return model


def _mul_options():
    options = schema_fb.MulOptionsT()
    options.fusedActivationFunction = schema_fb.ActivationFunctionType.NONE
    return schema_fb.BuiltinOptions.MulOptions, options


def _cast(src, dst):
    options = schema_fb.CastOptionsT()
    options.inDataType = src
    options.outDataType = dst
    return schema_fb.BuiltinOptions.CastOptions, options


class TestTFLiteBFloat16:
    def _compile_and_run(self, model_obj, inputs, ie_device, temp_dir):
        model_path = os.path.join(temp_dir, 'bf16.tflite')
        fb_utils.write_model(model_obj, model_path)
        core = ov.Core()
        ov_model = core.read_model(model_path)
        # bf16 results are compared exactly against a bf16-rounded reference, so the inference precision is not
        # lowered further and the FP16 compression of the precision fixture is not applied.
        config = {'INFERENCE_PRECISION_HINT': 'f32'} if ie_device in ('CPU', 'GPU') else {}
        compiled_model = core.compile_model(ov_model, ie_device, config)
        return ov_model, compiled_model(inputs)[compiled_model.output(0)]

    @staticmethod
    def _executes_bf16(ie_device):
        return ie_device == 'CPU' and 'BF16' in ov.Core().get_property('CPU', 'OPTIMIZATION_CAPABILITIES')

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_cast_f32_to_bf16(self, ie_device, precision, temp_dir):
        # f32 -> bf16 -> f32: values that need rounding (to nearest even), ties, signed zero, infinities, and
        # values at the f32 range limit that round to infinity in bf16.
        x = np.array([0.0, -0.0, 1.0, -2.5, 1.00390625, 1.01171875, 1.001, 3.14159265, -1e-3, 65504.0, 1e30,
                      -3.4e38, 3.4028235e38, np.inf, -np.inf, 1e-40], dtype=np.float32)
        model = build_model(
            tensors=[(b"x", x.shape, _FLOAT32, None), (b"x_bf16", x.shape, _BFLOAT16, None),
                     (b"y", x.shape, _FLOAT32, None)],
            operators=[(schema_fb.BuiltinOperator.CAST, *_cast(_FLOAT32, _BFLOAT16), [0], [1]),
                       (schema_fb.BuiltinOperator.CAST, *_cast(_BFLOAT16, _FLOAT32), [1], [2])],
            inputs=[0], outputs=[2])
        _, got = self._compile_and_run(model, [x], ie_device, temp_dir)
        expected = round_to_bf16(x)
        # Subnormal bf16 results may be flushed to zero by plugins.
        normal = (expected == 0) | (np.abs(expected) >= np.finfo(np.float32).tiny)
        assert_bf16_result(got[normal], expected[normal], self._executes_bf16(ie_device))

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_bf16_weights_dequantize(self, ie_device, precision, temp_dir):
        # bf16 constant weights dequantized to f32, as in models that ship bf16 weights with f32 compute.
        rng = np.random.default_rng(42)
        x = rng.normal(size=(2, 16)).astype(np.float32)
        w_bits = to_bf16_bits(rng.normal(size=(16,)).astype(np.float32))
        model = build_model(
            tensors=[(b"x", x.shape, _FLOAT32, None), (b"w_bf16", w_bits.shape, _BFLOAT16, w_bits.tobytes()),
                     (b"w", w_bits.shape, _FLOAT32, None), (b"y", x.shape, _FLOAT32, None)],
            operators=[(schema_fb.BuiltinOperator.DEQUANTIZE, 0, None, [1], [2]),
                       (schema_fb.BuiltinOperator.MUL, *_mul_options(), [0, 2], [3])],
            inputs=[0], outputs=[3])
        _, got = self._compile_and_run(model, [x], ie_device, temp_dir)
        # f32 compute: exact up to f32 rounding on CPU/GPU; other devices may compute in f16.
        rtol = 1e-6 if ie_device in ('CPU', 'GPU') else 1e-2
        np.testing.assert_allclose(got, x * from_bf16_bits(w_bits), rtol=rtol, atol=0 if rtol < 1e-2 else 1e-3)

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_bf16_activations(self, ie_device, precision, temp_dir, request):
        # bf16 activations multiplied by bf16 weights. The product of two bf16 values is exact in f32, so the
        # result is the product rounded once to bf16, wherever the plugin rounds.
        if ie_device == 'NPU':
            # Remove when the NPU compiler supports bf16 element-wise operations.
            request.applymarker(pytest.mark.xfail(reason="NPU compiler fails on bf16 element-wise operations",
                                                  strict=False))
        rng = np.random.default_rng(7)
        x = rng.normal(size=(3, 8)).astype(np.float32)
        w_bits = to_bf16_bits(rng.normal(size=(8,)).astype(np.float32))
        model = build_model(
            tensors=[(b"x", x.shape, _FLOAT32, None), (b"x_bf16", x.shape, _BFLOAT16, None),
                     (b"w_bf16", w_bits.shape, _BFLOAT16, w_bits.tobytes()),
                     (b"y_bf16", x.shape, _BFLOAT16, None), (b"y", x.shape, _FLOAT32, None)],
            operators=[(schema_fb.BuiltinOperator.CAST, *_cast(_FLOAT32, _BFLOAT16), [0], [1]),
                       (schema_fb.BuiltinOperator.MUL, *_mul_options(), [1, 2], [3]),
                       (schema_fb.BuiltinOperator.CAST, *_cast(_BFLOAT16, _FLOAT32), [3], [4])],
            inputs=[0], outputs=[4])
        ov_model, got = self._compile_and_run(model, [x], ie_device, temp_dir)
        assert any(op.get_output_element_type(0) == ov.Type.bf16 for op in ov_model.get_ordered_ops()), \
            "Expected bf16 tensors in the converted model"
        expected = round_to_bf16(round_to_bf16(x) * from_bf16_bits(w_bits))
        assert_bf16_result(got, expected, self._executes_bf16(ie_device))

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_bf16_model_io(self, ie_device, precision, temp_dir):
        # bf16 model inputs and outputs are kept as bf16.
        shape = [2, 4]
        model = build_model(
            tensors=[(b"a", shape, _BFLOAT16, None), (b"b", shape, _BFLOAT16, None), (b"y", shape, _BFLOAT16, None)],
            operators=[(schema_fb.BuiltinOperator.MUL, *_mul_options(), [0, 1], [2])],
            inputs=[0, 1], outputs=[2])
        model_path = os.path.join(temp_dir, 'bf16_io.tflite')
        fb_utils.write_model(model, model_path)
        ov_model = ov.Core().read_model(model_path)
        assert [port.get_element_type() for port in ov_model.inputs] == [ov.Type.bf16, ov.Type.bf16]
        assert ov_model.outputs[0].get_element_type() == ov.Type.bf16
