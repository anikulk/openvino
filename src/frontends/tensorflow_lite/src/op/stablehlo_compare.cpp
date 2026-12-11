// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <memory>
#include <string>

#include "op_translation_utils.hpp"
#include "openvino/frontend/tensorflow_lite/node_context.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/is_nan.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/less_eq.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/logical_not.hpp"
#include "openvino/op/logical_or.hpp"
#include "openvino/op/not_equal.hpp"
#include "tflite_ops/tflite_quantize.hpp"
#include "utils.hpp"

using namespace ov::op;

namespace ov::frontend::tensorflow_lite::op {

namespace {

Output<Node> plain_compare(const std::string& direction, const Output<Node>& lhs, const Output<Node>& rhs) {
    if (direction == "EQ")
        return std::make_shared<v1::Equal>(lhs, rhs);
    if (direction == "NE")
        return std::make_shared<v1::NotEqual>(lhs, rhs);
    if (direction == "GE")
        return std::make_shared<v1::GreaterEqual>(lhs, rhs);
    if (direction == "GT")
        return std::make_shared<v1::Greater>(lhs, rhs);
    if (direction == "LE")
        return std::make_shared<v1::LessEqual>(lhs, rhs);
    if (direction == "LT")
        return std::make_shared<v1::Less>(lhs, rhs);
    FRONT_END_OP_CONVERSION_CHECK(false, "STABLEHLO_COMPARE: unsupported comparison_direction ", direction);
    return {};
}

/// IEEE-754 totalOrder comparison of floating-point tensors:
///   -Inf < ... < -0.0 < +0.0 < ... < +Inf < NaN
/// EQ holds for bit-identical values, so -0.0 != +0.0 and NaN == NaN.
/// The sign of zero is recovered from 1/x (-Inf for -0.0, +Inf for +0.0); for any
/// other pair of equal values 1/lhs == 1/rhs, so it only matters when lhs == rhs.
/// Without a bitcast the sign and payload of a NaN are not observable, therefore
/// every NaN is treated as the canonical positive NaN: it is greater than all
/// non-NaN values and equal to any other NaN.
Output<Node> total_order_compare(const std::string& direction, const Output<Node>& lhs, const Output<Node>& rhs) {
    const auto one = v0::Constant::create(lhs.get_element_type(), Shape{}, {1});
    const auto lhs_nan = std::make_shared<v10::IsNaN>(lhs);
    const auto rhs_nan = std::make_shared<v10::IsNaN>(rhs);
    const auto lhs_inv = std::make_shared<v1::Divide>(one, lhs);
    const auto rhs_inv = std::make_shared<v1::Divide>(one, rhs);
    const auto num_eq = std::make_shared<v1::Equal>(lhs, rhs);

    // a < b in total order: ordinary a < b, or -0.0 vs +0.0, or a non-NaN value vs NaN.
    auto less = [&](const Output<Node>& a,
                    const Output<Node>& b,
                    const Output<Node>& a_inv,
                    const Output<Node>& b_inv,
                    const Output<Node>& a_nan,
                    const Output<Node>& b_nan) -> Output<Node> {
        const auto num_lt = std::make_shared<v1::Less>(a, b);
        const auto zero_lt = std::make_shared<v1::LogicalAnd>(num_eq, std::make_shared<v1::Less>(a_inv, b_inv));
        const auto nan_lt = std::make_shared<v1::LogicalAnd>(std::make_shared<v1::LogicalNot>(a_nan), b_nan);
        return std::make_shared<v1::LogicalOr>(std::make_shared<v1::LogicalOr>(num_lt, zero_lt), nan_lt);
    };
    // a == b in total order: equal values with the same zero sign, or both NaN.
    auto equal = [&]() -> Output<Node> {
        const auto same_value = std::make_shared<v1::LogicalAnd>(num_eq, std::make_shared<v1::Equal>(lhs_inv, rhs_inv));
        return std::make_shared<v1::LogicalOr>(same_value, std::make_shared<v1::LogicalAnd>(lhs_nan, rhs_nan));
    };

    // The order is total, so exactly one of LT, EQ, GT holds and the remaining
    // directions are negations.
    if (direction == "LT")
        return less(lhs, rhs, lhs_inv, rhs_inv, lhs_nan, rhs_nan);
    if (direction == "GT")
        return less(rhs, lhs, rhs_inv, lhs_inv, rhs_nan, lhs_nan);
    if (direction == "GE")
        return std::make_shared<v1::LogicalNot>(less(lhs, rhs, lhs_inv, rhs_inv, lhs_nan, rhs_nan));
    if (direction == "LE")
        return std::make_shared<v1::LogicalNot>(less(rhs, lhs, rhs_inv, lhs_inv, rhs_nan, lhs_nan));
    if (direction == "EQ")
        return equal();
    if (direction == "NE")
        return std::make_shared<v1::LogicalNot>(equal());
    FRONT_END_OP_CONVERSION_CHECK(false, "STABLEHLO_COMPARE: unsupported comparison_direction ", direction);
    return {};
}

}  // namespace

/// \brief Translate STABLEHLO_COMPARE (stablehlo.compare).
/// Inputs: [lhs, rhs] of the same element type. Output: boolean tensor.
/// Options (BuiltinOptions2 StablehloCompareOptions):
///   comparison_direction: EQ, NE, GE, GT, LE, LT
///   compare_type: NOTYPE, FLOAT, FLOAT_TOTAL_ORDER, SIGNED, UNSIGNED
/// Lowering:
///   - floating point with NOTYPE/FLOAT: IEEE-754 quiet comparison (plain OV comparison ops);
///   - floating point with FLOAT_TOTAL_ORDER: IEEE-754 totalOrder, see total_order_compare();
///   - integer and boolean: the element type defines the order (signed/unsigned) as in the
///     StableHLO spec, where SIGNED/UNSIGNED are deprecated aliases of NOTYPE; boolean is
///     ordered as false < true;
///   - quantized inputs are dequantized first (dequantize_compare); dequantized values are
///     finite and never -0.0, so the plain comparison is exact for every compare_type.
OutputVector stablehlo_compare(const ov::frontend::tensorflow_lite::NodeContext& node) {
    auto inputs = node.get_inputs();
    FRONT_END_OP_CONVERSION_CHECK(inputs.size() == 2, "STABLEHLO_COMPARE expects 2 inputs, got ", inputs.size());
    const bool quantized =
        ov::is_type<TFLQuantize>(inputs[0].get_node()) || ov::is_type<TFLQuantize>(inputs[1].get_node());
    ov::frontend::tensorflow_lite::dequantize_inputs(inputs, node.get_decoder());
    const auto& lhs = inputs[0];
    const auto& rhs = inputs[1];

    const auto direction = node.get_attribute<std::string>("comparison_direction");
    const auto compare_type = node.get_attribute<std::string>("compare_type");

    const auto& type = lhs.get_element_type();
    FRONT_END_OP_CONVERSION_CHECK(type.is_static(), "STABLEHLO_COMPARE: unsupported input element type ", type);
    FRONT_END_OP_CONVERSION_CHECK(rhs.get_element_type() == type,
                                  "STABLEHLO_COMPARE: lhs and rhs element types differ: ",
                                  type,
                                  " vs ",
                                  rhs.get_element_type());

    Output<Node> result;
    if (quantized) {
        result = plain_compare(direction, lhs, rhs);
    } else if (type.is_real()) {
        FRONT_END_OP_CONVERSION_CHECK(
            compare_type == "NOTYPE" || compare_type == "FLOAT" || compare_type == "FLOAT_TOTAL_ORDER",
            "STABLEHLO_COMPARE: compare_type ",
            compare_type,
            " is not supported for floating-point element type ",
            type);
        result = compare_type == "FLOAT_TOTAL_ORDER" ? total_order_compare(direction, lhs, rhs)
                                                     : plain_compare(direction, lhs, rhs);
    } else {
        // Integer and boolean types have a single (total) order defined by the element type,
        // so every compare_type results in the same comparison.
        result = plain_compare(direction, lhs, rhs);
    }
    result.get_node()->set_friendly_name(node.get_name());
    return {result};
}

}  // namespace ov::frontend::tensorflow_lite::op
