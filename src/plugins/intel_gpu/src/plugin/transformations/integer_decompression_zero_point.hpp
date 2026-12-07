// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"
#include "openvino/pass/pass.hpp"

namespace ov::intel_gpu {

/**
 * @brief Rewrites the zero point of unsigned compressed weights (u2/u4/u8) that is stored as a float
 * constant but holds only integers to an integer (u8) constant: Subtract(Convert(W), Constant<f32>{2.0})
 * becomes Subtract(Convert(W), Convert(Constant<u8>{2})). The weight-compression fast paths (oneDNN,
 * CM) accept integer zero points only, so a float one sends the FullyConnected to the reference kernel.
 */
class NarrowDecompressionZeroPoint : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ov::intel_gpu::NarrowDecompressionZeroPoint");
    NarrowDecompressionZeroPoint();
};

/**
 * @brief Rewrites u2 weights with a single half-integer zero point z (e.g. centered int2: z = 1.5,
 * w = s * (u - 1.5)) feeding a MatMul to the integer zero point ceil(z) plus a correction after the
 * MatMul: x * (s * (u - z)) = x * (s * (u - ceil(z))) + (ceil(z) - z) * s * sum_k(x).
 * Only per-tensor and per-output-channel scales are handled. The integer zero point lets the
 * FullyConnected use the compressed-weights fast path; the correction is a ReduceSum, a Multiply and an Add.
 */
class ConvertHalfIntegerZeroPointToCorrection : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ov::intel_gpu::ConvertHalfIntegerZeroPointToCorrection");
    ConvertHalfIntegerZeroPointToCorrection();
};

}  // namespace ov::intel_gpu
