// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "op_translation_utils.hpp"
#include "openvino/frontend/tensorflow_lite/node_context.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cum_sum.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/is_nan.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/logical_not.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_prod.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/topk.hpp"
#include "utils.hpp"

using namespace ov::op;

namespace ov::frontend::tensorflow_lite::op {

namespace {

struct SortKey {
    size_t operand;
    bool descending;
    bool total_order;
    bool zero_canonicalized;
};

class SortLowering {
public:
    SortLowering(const Output<Node>& reference, int64_t axis) : m_axis(axis) {
        const auto& shape = reference.get_partial_shape();
        const auto rank = static_cast<size_t>(shape.rank().get_length());
        const auto axis_index = static_cast<size_t>(axis);
        m_shape = std::make_shared<v3::ShapeOf>(reference, element::i32);
        m_axis_const = i32_const(axis);
        if (shape.is_static()) {
            const auto& dims = shape.to_shape();
            const auto inner =
                std::accumulate(dims.begin() + axis_index + 1, dims.end(), size_t{1}, std::multiplies<>());
            const auto total = shape_size(dims);
            FRONT_END_OP_CONVERSION_CHECK(total <= static_cast<size_t>(std::numeric_limits<int32_t>::max()),
                                          "STABLEHLO_SORT: operands with more than 2^31-1 elements are not supported");
            m_length = i32_const(static_cast<int64_t>(dims[axis_index]));
            m_inner = i32_const(static_cast<int64_t>(inner));
            m_total = i32_const(static_cast<int64_t>(total));
            m_inner_is_one = inner == 1;
        } else {
            const auto zero = i32_const(0);
            m_length = std::make_shared<v8::Gather>(m_shape, m_axis_const, zero);
            const auto inner_dims =
                std::make_shared<v8::Slice>(m_shape,
                                            i32_const(std::vector<int64_t>{axis + 1}),
                                            i32_const(std::vector<int64_t>{static_cast<int64_t>(rank)}),
                                            i32_const(std::vector<int64_t>{1}));
            m_inner = std::make_shared<v1::ReduceProd>(inner_dims, zero, false);
            m_total = std::make_shared<v1::ReduceProd>(m_shape, zero, false);
            m_inner_is_one = axis_index + 1 == rank;
        }
        std::vector<int64_t> column(rank, 1);
        column[axis_index] = -1;
        m_column_shape = v0::Constant::create(element::i64, Shape{rank}, column);
    }

    // Positions 0..n-1 along the sort axis, broadcast to the shape of the operands (i32).
    Output<Node> iota() {
        if (!m_iota.get_node()) {
            const auto range = std::make_shared<v4::Range>(i32_const(0), m_length, i32_const(1), element::i32);
            const auto column = std::make_shared<v1::Reshape>(range, m_column_shape, false);
            m_iota = std::make_shared<v3::Broadcast>(column, m_shape);
        }
        return m_iota;
    }

    // GatherElements(data, indices, axis), expressed as Gather-8 on the flattened data with linear indices
    // (the NPU compiler returns wrong values for GatherElements on 32/64-bit integer data, which is the type of
    // payloads such as argsort indices and of the permutations composed here).
    Output<Node> gather(const Output<Node>& data, const Output<Node>& indices) {
        if (!m_offsets.get_node()) {
            // linear position of every element minus its position along the axis times the inner size
            const auto range = std::make_shared<v4::Range>(i32_const(0), m_total, i32_const(1), element::i32);
            const auto linear = std::make_shared<v1::Reshape>(range, m_shape, false);
            m_offsets = std::make_shared<v1::Subtract>(linear, scale_by_inner(iota()));
        }
        const auto flat =
            std::make_shared<v1::Reshape>(data, v0::Constant::create(element::i64, Shape{1}, {-1}), false);
        const auto linear_indices = std::make_shared<v1::Add>(m_offsets, scale_by_inner(indices));
        return std::make_shared<v8::Gather>(flat, linear_indices, i32_const(0));
    }

    // Sorts `key` along the axis and returns the permutation (i32 indices into `key`). `values` receives the
    // sorted key when it equals the TopK values output (no key conversion), otherwise it is left empty.
    Output<Node> sort(const Output<Node>& key, const SortKey& spec, bool stable, Output<Node>& values) {
        auto x = key;
        const auto type = key.get_element_type();
        // TopK-compatible types; the conversions preserve the order.
        if (type == element::boolean || type == element::i8 || type == element::u8 || type == element::i16 ||
            type == element::u16) {
            x = std::make_shared<v0::Convert>(key, element::i32);
        } else if (type == element::bf16) {
            x = std::make_shared<v0::Convert>(key, element::f32);
        }
        const bool total_order = spec.total_order && x.get_element_type().is_real();
        auto topk_input = x;
        if (total_order) {
            // TopK must not see NaN. NaN is replaced by 1 (any value other than 0 keeps the zeros contiguous)
            // and moved to its totalOrder position by the partition below.
            topk_input = std::make_shared<v1::Select>(std::make_shared<v10::IsNaN>(x),
                                                      v0::Constant::create(x.get_element_type(), Shape{}, {1}),
                                                      x);
        }
        const auto topk = std::make_shared<v11::TopK>(topk_input,
                                                      m_length,
                                                      m_axis,
                                                      spec.descending ? TopKMode::MAX : TopKMode::MIN,
                                                      TopKSortType::SORT_VALUES,
                                                      element::i32,
                                                      stable);
        const Output<Node> permutation = topk->output(1);
        values = x == key && !total_order ? topk->output(0) : Output<Node>();
        if (!total_order)
            return permutation;

        // totalOrder: NaN (treated as +NaN) is after +inf, so all NaNs go to the end (ascending) or the front
        // (descending) by a stable partition of the sorted row. Unless the comparator canonicalizes zeros,
        // -0 < +0: the zeros are contiguous in the sorted row and are partitioned by sign the same way. The
        // zeros are never NaN, so both partitions add up. dest[i] is the final position of sorted element i.
        const auto sorted_keys = topk->output(0);
        const auto sorted_nan = std::make_shared<v10::IsNaN>(gather(x, permutation));
        const Output<Node> nan_second =
            spec.descending ? Output<Node>(std::make_shared<v1::LogicalNot>(sorted_nan)) : Output<Node>(sorted_nan);
        Output<Node> dest = std::make_shared<v1::Add>(iota(), partition_shift(Output<Node>(), nan_second));
        if (!spec.zero_canonicalized) {
            const auto zero = v0::Constant::create(x.get_element_type(), Shape{}, {0});
            const auto one = v0::Constant::create(x.get_element_type(), Shape{}, {1});
            const auto zeros = std::make_shared<v1::Equal>(sorted_keys, zero);
            const auto negative = std::make_shared<v1::Less>(std::make_shared<v1::Divide>(one, sorted_keys), zero);
            const Output<Node> zero_second =
                spec.descending ? Output<Node>(negative) : Output<Node>(std::make_shared<v1::LogicalNot>(negative));
            dest = std::make_shared<v1::Add>(dest, partition_shift(zeros, zero_second));
        }
        // dest holds distinct positions; sorting it gives the inverse permutation
        const auto inverse = std::make_shared<v11::TopK>(dest,
                                                         m_length,
                                                         m_axis,
                                                         TopKMode::MIN,
                                                         TopKSortType::SORT_VALUES,
                                                         element::i32,
                                                         false);
        return gather(permutation, inverse->output(1));
    }

private:
    static std::shared_ptr<v0::Constant> i32_const(int64_t value) {
        return v0::Constant::create(element::i32, Shape{}, {value});
    }

    static std::shared_ptr<v0::Constant> i32_const(const std::vector<int64_t>& values) {
        return v0::Constant::create(element::i32, Shape{values.size()}, values);
    }

    Output<Node> scale_by_inner(const Output<Node>& positions) const {
        return m_inner_is_one ? positions : std::make_shared<v1::Multiply>(positions, m_inner)->output(0);
    }

    // Position shift of a stable partition that moves the `second` elements of `group` (a contiguous range of
    // the row, or the whole row if `group` is empty) behind the other elements of the group.
    Output<Node> partition_shift(const Output<Node>& group, const Output<Node>& second) const {
        Output<Node> first = std::make_shared<v1::LogicalNot>(second);
        Output<Node> second_in_group = second;
        if (group.get_node()) {
            first = std::make_shared<v1::LogicalAnd>(group, first);
            second_in_group = std::make_shared<v1::LogicalAnd>(group, second);
        }
        const auto first_mask = std::make_shared<v0::Convert>(first, element::i32);
        const auto second_mask = std::make_shared<v0::Convert>(second_in_group, element::i32);
        const auto firsts_before = std::make_shared<v0::CumSum>(first_mask, m_axis_const, true);
        const auto seconds_before = std::make_shared<v0::CumSum>(second_mask, m_axis_const, true);
        const auto firsts = std::make_shared<v1::ReduceSum>(first_mask, m_axis_const, true);
        // a first element moves back by the seconds before it, a second element forward by the firsts after it
        const auto second_shift =
            std::make_shared<v1::Multiply>(second_mask, std::make_shared<v1::Subtract>(firsts, firsts_before));
        const auto first_shift = std::make_shared<v1::Multiply>(first_mask, seconds_before);
        return std::make_shared<v1::Subtract>(second_shift, first_shift);
    }

    int64_t m_axis;
    bool m_inner_is_one = false;
    Output<Node> m_shape;
    Output<Node> m_axis_const;
    Output<Node> m_length;
    Output<Node> m_inner;
    Output<Node> m_total;
    Output<Node> m_column_shape;
    Output<Node> m_iota;
    Output<Node> m_offsets;
};

// True if `input` is a constant whose values are the positions along `axis` (an argsort payload).
bool is_iota_along(const Output<Node>& input, int64_t axis) {
    const auto constant = ov::as_type_ptr<v0::Constant>(input.get_node_shared_ptr());
    if (!constant || !input.get_element_type().is_integral_number() || input.get_partial_shape().is_dynamic())
        return false;
    const auto& shape = constant->get_shape();
    const auto length = shape[static_cast<size_t>(axis)];
    if (length > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
        return false;
    const auto values = constant->cast_vector<int64_t>();
    size_t inner = 1;
    for (size_t i = static_cast<size_t>(axis) + 1; i < shape.size(); ++i)
        inner *= shape[i];
    for (size_t i = 0; i < values.size(); ++i) {
        if (values[i] != static_cast<int64_t>((i / inner) % length))
            return false;
    }
    return true;
}

}  // namespace

/// \brief Translate STABLEHLO_SORT (stablehlo.sort).
/// Inputs: N >= 1 tensors of the same shape; outputs: the N tensors permuted along `dimension`.
/// Options (BuiltinOptions2 StablehloSortOptions): dimension (may be negative), is_stable and the comparator
/// region (a subgraph). The comparator is classified by the decoder into lexicographic keys (see
/// decoder_flatbuffer.cpp): each key is one operand sorted ascending (LT) or descending (GT), optionally with
/// IEEE totalOrder (STABLEHLO_COMPARE FLOAT_TOTAL_ORDER) and with the JAX -0/NaN canonicalization.
///
/// Lowering: TopK-11 with k = dim size returns the permutation of the most significant key. Additional keys
/// are sorted first (least significant first) and the following passes use stable TopK, so the chain yields
/// the lexicographic order. Every output is the operand gathered with the permutation along the axis; a
/// constant iota payload (argsort) is replaced by the permutation itself. Under totalOrder, TopK sorts the
/// key with NaN replaced, then NaNs are moved behind +inf (in front of it when descending) and, unless the
/// comparator canonicalizes zeros, -0 in front of +0 by stable partitions of the sorted row (CumSum), whose
/// positions are inverted with a second TopK.
/// Not distinguishable without a bitcast: the NaN sign and payload; all NaNs sort as positive NaNs.
OutputVector stablehlo_sort(const ov::frontend::tensorflow_lite::NodeContext& node) {
    const auto num_operands = node.get_input_size();
    FRONT_END_OP_CONVERSION_CHECK(num_operands >= 1, "STABLEHLO_SORT: expected at least one operand");
    OutputVector inputs;
    for (size_t i = 0; i < num_operands; ++i)
        inputs.push_back(node.get_input(static_cast<int>(i)));

    const auto& shape = inputs[0].get_partial_shape();
    FRONT_END_OP_CONVERSION_CHECK(shape.rank().is_static() && shape.rank().get_length() > 0,
                                  "STABLEHLO_SORT: operands must have a static, non-zero rank");
    const int64_t rank = shape.rank().get_length();
    for (const auto& input : inputs) {
        FRONT_END_OP_CONVERSION_CHECK(input.get_partial_shape().compatible(shape),
                                      "STABLEHLO_SORT: all operands must have the same shape, got ",
                                      shape,
                                      " and ",
                                      input.get_partial_shape());
        FRONT_END_OP_CONVERSION_CHECK(input.get_element_type() != element::string,
                                      "STABLEHLO_SORT: string operands are not supported");
    }
    int64_t axis = node.get_attribute<int64_t>("dimension", 0);
    FRONT_END_OP_CONVERSION_CHECK(axis >= -rank && axis < rank,
                                  "STABLEHLO_SORT: dimension ",
                                  axis,
                                  " is out of range for rank ",
                                  rank);
    if (axis < 0)
        axis += rank;
    const bool is_stable = node.get_attribute<bool>("is_stable", false);

    const auto comparator = node.get_attribute_as_any("comparator");
    FRONT_END_OP_CONVERSION_CHECK(!comparator.empty(), "STABLEHLO_SORT: comparator_subgraph_index is missing");
    FRONT_END_OP_CONVERSION_CHECK(!comparator.is<std::string>(),
                                  "STABLEHLO_SORT: unsupported comparator (",
                                  comparator.is<std::string>() ? comparator.as<std::string>() : std::string(),
                                  "). Supported comparators are LESS/GREATER (or STABLEHLO_COMPARE LT/GT) of "
                                  "(lhs, rhs) of one operand, optionally lexicographic over several operands");
    std::vector<SortKey> keys;
    for (const auto& key : comparator.as<std::vector<ov::AnyMap>>()) {
        const auto operand = key.at("operand").as<int64_t>();
        FRONT_END_OP_CONVERSION_CHECK(operand >= 0 && static_cast<size_t>(operand) < num_operands,
                                      "STABLEHLO_SORT: comparator key refers to operand ",
                                      operand);
        keys.push_back({static_cast<size_t>(operand),
                        key.at("descending").as<bool>(),
                        key.at("total_order").as<bool>(),
                        key.at("zero_canonicalized").as<bool>()});
        FRONT_END_OP_CONVERSION_CHECK(
            !inputs[operand].get_element_type().is_dynamic() && inputs[operand].get_element_type() != element::string,
            "STABLEHLO_SORT: unsupported key type ",
            inputs[operand].get_element_type());
    }
    FRONT_END_OP_CONVERSION_CHECK(!keys.empty(), "STABLEHLO_SORT: comparator without keys");

    // Sorting along a dimension of size 0 or 1 is the identity.
    if (shape[static_cast<size_t>(axis)].is_static() && shape[static_cast<size_t>(axis)].get_length() <= 1)
        return inputs;

    SortLowering lowering(inputs[0], axis);
    Output<Node> permutation;
    Output<Node> values;
    for (auto key = keys.rbegin(); key != keys.rend(); ++key) {
        const bool first_pass = !permutation.get_node();
        // The first pass has to keep the input order of equal elements only when that order is observable:
        // there are other operands, or the key is a float type (-0/+0 and NaN payloads compare equal).
        const bool stable =
            !first_pass || (is_stable && (num_operands > 1 || inputs[key->operand].get_element_type().is_real()));
        const auto key_input = first_pass ? inputs[key->operand] : lowering.gather(inputs[key->operand], permutation);
        const auto step = lowering.sort(key_input, *key, stable, values);
        permutation = first_pass ? step : lowering.gather(permutation, step);
    }

    OutputVector outputs;
    for (size_t i = 0; i < num_operands; ++i) {
        Output<Node> output;
        if (keys.size() == 1 && i == keys[0].operand && values.get_node()) {
            output = values;
        } else if (is_iota_along(inputs[i], axis)) {
            output = std::make_shared<v0::Convert>(permutation, inputs[i].get_element_type());
        } else {
            output = lowering.gather(inputs[i], permutation);
        }
        outputs.push_back(output);
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        const auto name = num_operands > 1 ? node.get_name() + ":" + std::to_string(i) : node.get_name();
        outputs[i].get_node()->set_friendly_name(name);
    }
    return outputs;
}

}  // namespace ov::frontend::tensorflow_lite::op
