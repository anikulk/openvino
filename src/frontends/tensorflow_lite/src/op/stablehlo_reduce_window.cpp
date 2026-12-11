// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "op_translation_utils.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/frontend/tensorflow_lite/node_context.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/avg_pool.hpp"
#include "openvino/op/bitwise_and.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cum_sum.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/logical_or.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/pad.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "utils.hpp"

using namespace ov::op;

namespace ov::frontend::tensorflow_lite::op {

namespace {

enum class Body { Add, Mul, Max, Min, And, Or };

// Windows of up to this many elements along one axis are reduced with one Gather per window element; larger
// windows use partial reductions over 2^k elements (about 3 * log2(window) ops instead of 2 * window).
constexpr int64_t kMaxDirectWindow = 4;

// Unit-step selections of more than this many elements use Slice instead of Gather.
constexpr int64_t kMaxGatherIndices = 1024;

std::shared_ptr<v0::Constant> i64_const(const std::vector<int64_t>& values) {
    return v0::Constant::create(element::i64, Shape{values.size()}, values);
}

Output<Node> combine(Body body, const Output<Node>& lhs, const Output<Node>& rhs) {
    switch (body) {
    case Body::Add:
        return std::make_shared<v1::Add>(lhs, rhs);
    case Body::Mul:
        return std::make_shared<v1::Multiply>(lhs, rhs);
    case Body::Max:
        return std::make_shared<v1::Maximum>(lhs, rhs);
    case Body::Min:
        return std::make_shared<v1::Minimum>(lhs, rhs);
    case Body::And:
        return std::make_shared<v1::LogicalAnd>(lhs, rhs);
    case Body::Or:
    default:
        return std::make_shared<v1::LogicalOr>(lhs, rhs);
    }
}

// Reduces the parts with a balanced tree of the body op.
Output<Node> reduce_tree(Body body, OutputVector parts) {
    while (parts.size() > 1) {
        OutputVector next;
        for (size_t i = 0; i + 1 < parts.size(); i += 2) {
            next.push_back(combine(body, parts[i], parts[i + 1]));
        }
        if (parts.size() % 2 != 0) {
            next.push_back(parts.back());
        }
        parts.swap(next);
    }
    return parts.front();
}

Output<Node> slice_axis(const Output<Node>& x,
                        int64_t axis,
                        int64_t length,
                        int64_t start,
                        int64_t stop,
                        int64_t step) {
    if (start == 0 && stop >= length && step == 1) {
        return x;
    }
    return std::make_shared<v8::Slice>(x, i64_const({start}), i64_const({stop}), i64_const({step}), i64_const({axis}));
}

// Selects x[start], x[start + step], ... (count elements) along `axis` with a Gather of constant indices: the
// NPU compiler returns wrong values for some strided or shifted Slices of one tensor that feed an element-wise op.
// Long unit-step ranges use Slice to keep the index constants small.
Output<Node> take_axis(const Output<Node>& x,
                       int64_t axis,
                       int64_t length,
                       int64_t start,
                       int64_t count,
                       int64_t step) {
    if (step == 1 && (count > kMaxGatherIndices || (start == 0 && count == length))) {
        return slice_axis(x, axis, length, start, start + count, 1);
    }
    std::vector<int32_t> indices(static_cast<size_t>(count));
    for (int64_t k = 0; k < count; ++k) {
        indices[k] = static_cast<int32_t>(start + k * step);
    }
    return std::make_shared<v8::Gather>(x,
                                        v0::Constant::create(element::i32, Shape{indices.size()}, indices),
                                        v0::Constant::create(element::i64, Shape{}, {axis}));
}

// Builds a 1-D i64 shape: entry i is values[i] if source_axes[i] < 0, otherwise dimension source_axes[i] of
// `source` (a constant if it is static, read with ShapeOf otherwise).
Output<Node> build_shape(const Output<Node>& source,
                         const std::vector<int64_t>& source_axes,
                         const std::vector<int64_t>& values) {
    const auto& shape = source.get_partial_shape();
    std::vector<int64_t> dims(source_axes.size());
    bool is_static = true;
    for (size_t i = 0; i < source_axes.size(); ++i) {
        if (source_axes[i] < 0) {
            dims[i] = values[i];
        } else if (shape[source_axes[i]].is_static()) {
            dims[i] = shape[source_axes[i]].get_length();
        } else {
            is_static = false;
        }
    }
    if (is_static) {
        return i64_const(dims);
    }
    const auto shape_of = std::make_shared<v3::ShapeOf>(source, element::i64);
    const auto zero = v0::Constant::create(element::i64, Shape{}, {0});
    OutputVector parts;
    for (size_t i = 0; i < source_axes.size(); ++i) {
        if (source_axes[i] >= 0 && shape[source_axes[i]].is_dynamic()) {
            parts.push_back(std::make_shared<v8::Gather>(shape_of, i64_const({source_axes[i]}), zero));
        } else {
            parts.push_back(i64_const({dims[i]}));
        }
    }
    return std::make_shared<v0::Concat>(parts, 0);
}

// Pads x with the scalar init. Integer data is padded by concatenating broadcast init blocks instead of Pad
// because the CPU plugin keeps the Pad value in f32, which is not exact for large integers.
Output<Node> pad_with_init(const Output<Node>& x,
                           const std::vector<int64_t>& pads_begin,
                           const std::vector<int64_t>& pads_end,
                           const Output<Node>& init) {
    if (!x.get_element_type().is_integral_number()) {
        return std::make_shared<v12::Pad>(x, i64_const(pads_begin), i64_const(pads_end), init, PadMode::CONSTANT);
    }
    Output<Node> y = x;
    const auto rank = pads_begin.size();
    for (size_t axis = 0; axis < rank; ++axis) {
        if (pads_begin[axis] == 0 && pads_end[axis] == 0) {
            continue;
        }
        std::vector<int64_t> source_axes(rank), values(rank, 0);
        std::iota(source_axes.begin(), source_axes.end(), 0);
        source_axes[axis] = -1;
        OutputVector parts;
        if (pads_begin[axis] > 0) {
            values[axis] = pads_begin[axis];
            parts.push_back(std::make_shared<v3::Broadcast>(init, build_shape(y, source_axes, values)));
        }
        parts.push_back(y);
        if (pads_end[axis] > 0) {
            values[axis] = pads_end[axis];
            parts.push_back(std::make_shared<v3::Broadcast>(init, build_shape(y, source_axes, values)));
        }
        y = std::make_shared<v0::Concat>(parts, static_cast<int64_t>(axis));
    }
    return y;
}

// Returns true if init_value is a constant that leaves every value unchanged under the body op, so that the
// final combination with init_value can be skipped.
bool is_identity(Body body, const Output<Node>& init_value) {
    const auto constant = ov::util::get_constant_from_source(init_value);
    if (!constant || shape_size(constant->get_shape()) != 1) {
        return false;
    }
    const auto type = constant->get_element_type();
    if (type == element::boolean) {
        const bool value = constant->cast_vector<int64_t>()[0] != 0;
        return (body == Body::And && value) || (body == Body::Or && !value);
    }
    if (type.is_real()) {
        const double value = constant->cast_vector<double>()[0];
        switch (body) {
        case Body::Add:
            return value == 0.0;
        case Body::Mul:
            return value == 1.0;
        case Body::Max:
            return std::isinf(value) && value < 0;
        case Body::Min:
            return std::isinf(value) && value > 0;
        default:
            return false;
        }
    }
    if (!type.is_integral_number() || type.bitwidth() > 64) {
        return false;
    }
    const auto bits = type.bitwidth();
    if (type.is_signed()) {
        const int64_t value = constant->cast_vector<int64_t>()[0];
        const int64_t max_value = bits == 64 ? std::numeric_limits<int64_t>::max() : (int64_t{1} << (bits - 1)) - 1;
        switch (body) {
        case Body::Add:
            return value == 0;
        case Body::Mul:
            return value == 1;
        case Body::Max:
            return value == -max_value - 1;
        case Body::Min:
            return value == max_value;
        default:
            return false;
        }
    }
    const uint64_t value = constant->cast_vector<uint64_t>()[0];
    const uint64_t max_value = bits == 64 ? std::numeric_limits<uint64_t>::max() : (uint64_t{1} << bits) - 1;
    switch (body) {
    case Body::Add:
        return value == 0;
    case Body::Mul:
        return value == 1;
    case Body::Max:
        return value == 0;
    case Body::Min:
        return value == max_value;
    default:
        return false;
    }
}

// Reduces windows of `window` elements spaced by `dilation` along one axis of static size `length`, starting
// at every `stride`-th position: y[i] = x[i * stride] op x[i * stride + dilation] op ... (no init value).
Output<Node> reduce_axis(Body body,
                         const Output<Node>& x,
                         int64_t axis,
                         int64_t length,
                         int64_t window,
                         int64_t stride,
                         int64_t dilation) {
    const int64_t out = (length - ((window - 1) * dilation + 1)) / stride + 1;
    OutputVector parts;
    if (window <= kMaxDirectWindow) {
        for (int64_t j = 0; j < window; ++j) {
            parts.push_back(take_axis(x, axis, length, j * dilation, out, stride));
        }
        return reduce_tree(body, parts);
    }
    // powers[k][i] reduces the 2^k elements x[i], x[i + dilation], ..., x[i + (2^k - 1) * dilation].
    std::vector<Output<Node>> powers{x};
    std::vector<int64_t> lengths{length};
    for (int64_t m = 1; 2 * m <= window; m *= 2) {
        const auto prev = powers.back();
        const int64_t prev_length = lengths.back();
        const int64_t next_length = prev_length - m * dilation;
        powers.push_back(combine(body,
                                 take_axis(prev, axis, prev_length, 0, next_length, 1),
                                 take_axis(prev, axis, prev_length, m * dilation, next_length, 1)));
        lengths.push_back(next_length);
    }
    // The window is the concatenation of power-of-two blocks given by the binary representation of `window`.
    int64_t offset = 0;
    for (int64_t k = static_cast<int64_t>(powers.size()) - 1; k >= 0; --k) {
        const int64_t block = int64_t{1} << k;
        if ((window & block) != 0) {
            parts.push_back(take_axis(powers[k], axis, lengths[k], offset * dilation, out, stride));
            offset += block;
        }
    }
    return reduce_tree(body, parts);
}

// Returns true if a window along one dimension covers only cells added by base dilation or padding. `next` holds,
// for every position of the padded dimension, the first input element at or after it with the same remainder
// modulo the window dilation.
bool has_fill_only_window(int64_t base_dilation,
                          int64_t crop_begin,
                          int64_t cropped_length,
                          int64_t pad_begin,
                          int64_t padded_length,
                          int64_t window,
                          int64_t stride,
                          int64_t dilation,
                          int64_t out) {
    if (base_dilation == 1 && padded_length == cropped_length) {
        return false;
    }
    constexpr int64_t none = std::numeric_limits<int64_t>::max();
    std::vector<int64_t> next(static_cast<size_t>(padded_length), none);
    for (int64_t p = padded_length - 1; p >= 0; --p) {
        const int64_t q = p - pad_begin;
        if (q >= 0 && q < cropped_length && (q + crop_begin) % base_dilation == 0) {
            next[p] = p;
        } else if (p + dilation < padded_length) {
            next[p] = next[p + dilation];
        }
    }
    for (int64_t o = 0; o < out; ++o) {
        const int64_t start = o * stride;
        if (next[start] > start + (window - 1) * dilation) {
            return true;
        }
    }
    return false;
}

std::vector<int64_t> get_dims(const ov::frontend::tensorflow_lite::NodeContext& node,
                              const std::string& name,
                              size_t size,
                              int64_t default_value) {
    auto values = node.get_attribute<std::vector<int64_t>>(name);
    if (values.empty()) {
        values.assign(size, default_value);
    }
    FRONT_END_OP_CONVERSION_CHECK(values.size() == size,
                                  "STABLEHLO_REDUCE_WINDOW: ",
                                  name,
                                  " has ",
                                  values.size(),
                                  " entries, expected ",
                                  size);
    return values;
}

}  // namespace

/// \brief Translate STABLEHLO_REDUCE_WINDOW (stablehlo.reduce_window).
/// Inputs: [input, init_value] with init_value a single element of the input type.
/// Options (BuiltinOptions2 StablehloReduceWindowOptions): window_dimensions, window_strides, base_dilations,
/// window_dilations, padding ([lo, hi] per dimension, negative values crop) and the body region (a subgraph)
/// with a single ADD/MUL/MAXIMUM/MINIMUM/LOGICAL_AND/LOGICAL_OR, as TFL or STABLEHLO_* builtins.
///
/// As in StableHLO and the TFLite kernel, the input is base-dilated (holes hold init_value), padded with
/// init_value or cropped, and every strided, dilated window is folded into init_value with the body op.
/// - Base dilation: Unsqueeze + Pad(init_value) + Reshape + Slice per dilated dimension; cropping: Slice;
///   padding: Pad(init_value). Integer data is padded with Concat of broadcast init_value blocks instead.
/// - Forward/reverse cumulative sums (window over a whole dimension padded by size - 1 on one side, zero
///   init_value): CumSum.
/// - Otherwise the windowed dimensions are moved last and the other dimensions are folded into the channel
///   dimension of a [1, C, windowed dims...] layout, then:
///   - floating-point max/min and boolean and/or (as max/min on 0/1 in f32) over up to 3 windowed dimensions:
///     MaxPool-8 (min as -MaxPool(-x)), as a 2D pool [1, C, 1, W] for a single windowed dimension;
///     floating-point sum without window dilation: AvgPool-1 * window size (3D sums as two 2D AvgPools).
///     Max/min with an infinite init_value use the separable lowering if a window covers only padding or holes,
///     since MaxPool returns the lowest finite value for a window of -inf values;
///   - everything else (integer types, products, dilated sums, more than 3 windowed dimensions): the windows are
///     separable, so the windowed dimensions are reduced one after the other with Gather (constant indices;
///     Slice for long unit-step ranges) and the body op: one Gather per window element for small windows,
///     reductions over 2^k elements combined by the binary representation of the window size for larger ones.
///     Integer results are exact.
/// The result is combined with init_value once, unless init_value is a constant identity of the body op.
OutputVector stablehlo_reduce_window(const ov::frontend::tensorflow_lite::NodeContext& node) {
    FRONT_END_OP_CONVERSION_CHECK(node.get_input_size() == 2,
                                  "STABLEHLO_REDUCE_WINDOW: only the single-input form (input, init_value) is "
                                  "supported, got ",
                                  node.get_input_size(),
                                  " inputs");
    const auto input = node.get_input(0);
    auto init_value = node.get_input(1);
    auto x = input;
    const auto input_type = x.get_element_type();
    FRONT_END_OP_CONVERSION_CHECK(
        input_type.is_real() || input_type.is_integral_number() || input_type == element::boolean,
        "STABLEHLO_REDUCE_WINDOW: unsupported element type ",
        input_type);
    FRONT_END_OP_CONVERSION_CHECK(init_value.get_element_type() == input_type,
                                  "STABLEHLO_REDUCE_WINDOW: input and init_value element types differ: ",
                                  input_type,
                                  " vs ",
                                  init_value.get_element_type());
    const auto& init_shape = init_value.get_partial_shape();
    FRONT_END_OP_CONVERSION_CHECK(init_shape.is_static() && shape_size(init_shape.to_shape()) == 1,
                                  "STABLEHLO_REDUCE_WINDOW: init_value must have exactly one element, got shape ",
                                  init_shape);
    const auto& input_shape = x.get_partial_shape();
    FRONT_END_OP_CONVERSION_CHECK(input_shape.rank().is_static() && input_shape.rank().get_length() > 0,
                                  "STABLEHLO_REDUCE_WINDOW: the input rank must be static and positive");
    const auto rank = static_cast<size_t>(input_shape.rank().get_length());

    const auto body_name = node.get_attribute<std::string>("body");
    Body body = Body::Add;
    if (body_name == "ADD") {
        body = Body::Add;
    } else if (body_name == "MUL") {
        body = Body::Mul;
    } else if (body_name == "MAX") {
        body = Body::Max;
    } else if (body_name == "MIN") {
        body = Body::Min;
    } else if (body_name == "AND") {
        body = Body::And;
    } else if (body_name == "OR") {
        body = Body::Or;
    } else {
        FRONT_END_OP_CONVERSION_CHECK(false,
                                      "STABLEHLO_REDUCE_WINDOW: unsupported body region (",
                                      body_name,
                                      "). Supported bodies apply one ADD, MULTIPLY, MAXIMUM, MINIMUM, AND or OR to "
                                      "(accumulator, element)");
    }
    const bool is_bool = input_type == element::boolean;
    if (is_bool) {
        // StableHLO add and maximum on booleans are logical or, multiply and minimum are logical and.
        body = (body == Body::Add || body == Body::Max || body == Body::Or) ? Body::Or : Body::And;
    } else {
        FRONT_END_OP_CONVERSION_CHECK(body != Body::And && body != Body::Or,
                                      "STABLEHLO_REDUCE_WINDOW: ",
                                      body_name,
                                      " bodies are supported for boolean data only, got ",
                                      input_type);
    }
    const bool identity_init = is_identity(body, init_value);

    const auto window = node.get_attribute<std::vector<int64_t>>("window_dimensions");
    FRONT_END_OP_CONVERSION_CHECK(window.size() == rank,
                                  "STABLEHLO_REDUCE_WINDOW: window_dimensions has ",
                                  window.size(),
                                  " entries, expected ",
                                  rank);
    const auto strides = get_dims(node, "window_strides", rank, 1);
    const auto base_dilations = get_dims(node, "base_dilations", rank, 1);
    const auto window_dilations = get_dims(node, "window_dilations", rank, 1);
    const auto padding = get_dims(node, "padding", 2 * rank, 0);
    for (size_t i = 0; i < rank; ++i) {
        FRONT_END_OP_CONVERSION_CHECK(
            window[i] > 0 && strides[i] > 0 && base_dilations[i] > 0 && window_dilations[i] > 0,
            "STABLEHLO_REDUCE_WINDOW: window_dimensions, window_strides, base_dilations "
            "and window_dilations must be positive (dimension ",
            i,
            ")");
    }

    // Boolean and/or are computed as max/min on 0/1 values in f32: exact and supported by pooling. 8/16-bit
    // integers are computed in i32: Gather, Maximum and Minimum have no reference implementation for all of them.
    auto compute_type = input_type;
    if (is_bool) {
        compute_type = element::f32;
        body = body == Body::Or ? Body::Max : Body::Min;
    } else if (input_type.is_integral_number() && input_type.bitwidth() < 32) {
        compute_type = element::i32;
    }
    if (compute_type != input_type) {
        x = std::make_shared<v0::Convert>(x, compute_type);
        init_value = std::make_shared<v0::Convert>(init_value, compute_type);
    }
    const auto element_type = x.get_element_type();
    Output<Node> init = init_value;
    if (init_shape.rank().get_length() != 0) {
        init = std::make_shared<v1::Reshape>(init_value, i64_const({}), false);
    }

    // Sizes of the dimensions that are dilated, padded or windowed; these must be static.
    std::vector<int64_t> length(rank, -1);
    for (size_t i = 0; i < rank; ++i) {
        const bool used = window[i] != 1 || strides[i] != 1 || base_dilations[i] != 1 || padding[2 * i] != 0 ||
                          padding[2 * i + 1] != 0;
        if (!used) {
            continue;
        }
        FRONT_END_OP_CONVERSION_CHECK(input_shape[i].is_static() && input_shape[i].get_length() > 0,
                                      "STABLEHLO_REDUCE_WINDOW: dimension ",
                                      i,
                                      " is windowed, dilated or padded and must have a static positive size, got ",
                                      input_shape[i]);
        length[i] = input_shape[i].get_length();
    }

    // Base dilation: x[..., n, ...] -> [..., n, 1, ...] -> Pad(init) -> [..., n, b, ...] -> [..., n * b, ...]
    // -> drop the trailing b - 1 elements.
    for (size_t d = 0; d < rank; ++d) {
        const int64_t dilation = base_dilations[d];
        if (dilation == 1) {
            continue;
        }
        const auto axis = static_cast<int64_t>(d);
        const auto unsqueezed = std::make_shared<v0::Unsqueeze>(x, i64_const({axis + 1}));
        std::vector<int64_t> pads_end(rank + 1, 0);
        pads_end[d + 1] = dilation - 1;
        const auto padded = pad_with_init(unsqueezed, std::vector<int64_t>(rank + 1, 0), pads_end, init);
        std::vector<int64_t> source_axes(rank), values(rank, 0);
        for (size_t i = 0; i < rank; ++i) {
            source_axes[i] = static_cast<int64_t>(i < d ? i : i + 1);
        }
        source_axes[d] = -1;
        values[d] = length[d] * dilation;
        const auto merged = std::make_shared<v1::Reshape>(padded, build_shape(padded, source_axes, values), false);
        const int64_t dilated_length = (length[d] - 1) * dilation + 1;
        x = slice_axis(merged, axis, values[d], 0, dilated_length, 1);
        length[d] = dilated_length;
    }

    // Negative padding crops, positive padding is filled with init_value.
    std::vector<int64_t> crop_begin(rank, 0), crop_end(rank, 0), pads_begin(rank, 0), pads_end(rank, 0);
    std::vector<int64_t> crop_axes;
    bool need_pad = false;
    for (size_t i = 0; i < rank; ++i) {
        const int64_t lo = padding[2 * i], hi = padding[2 * i + 1];
        if (lo < 0 || hi < 0) {
            crop_axes.push_back(static_cast<int64_t>(i));
            crop_begin[i] = std::max<int64_t>(-lo, 0);
            crop_end[i] = length[i] - std::max<int64_t>(-hi, 0);
            FRONT_END_OP_CONVERSION_CHECK(crop_end[i] > crop_begin[i],
                                          "STABLEHLO_REDUCE_WINDOW: negative padding removes all elements of "
                                          "dimension ",
                                          i);
            length[i] = crop_end[i] - crop_begin[i];
        }
        pads_begin[i] = std::max<int64_t>(lo, 0);
        pads_end[i] = std::max<int64_t>(hi, 0);
        need_pad = need_pad || pads_begin[i] > 0 || pads_end[i] > 0;
    }
    if (!crop_axes.empty()) {
        std::vector<int64_t> starts, stops;
        for (const auto axis : crop_axes) {
            starts.push_back(crop_begin[axis]);
            stops.push_back(crop_end[axis]);
        }
        x = std::make_shared<v8::Slice>(x,
                                        i64_const(starts),
                                        i64_const(stops),
                                        i64_const(std::vector<int64_t>(starts.size(), 1)),
                                        i64_const(crop_axes));
    }

    // Output sizes; windowed dimensions are the ones with a window or stride.
    std::vector<int64_t> padded_length(rank, -1), out_length(rank, -1);
    std::vector<int64_t> windowed;
    for (size_t i = 0; i < rank; ++i) {
        if (length[i] < 0) {
            continue;
        }
        padded_length[i] = length[i] + pads_begin[i] + pads_end[i];
        const int64_t dilated_window = (window[i] - 1) * window_dilations[i] + 1;
        FRONT_END_OP_CONVERSION_CHECK(padded_length[i] >= dilated_window,
                                      "STABLEHLO_REDUCE_WINDOW: the window (",
                                      dilated_window,
                                      " elements after dilation) is larger than the padded input (",
                                      padded_length[i],
                                      " elements) in dimension ",
                                      i,
                                      "; empty outputs are not supported");
        out_length[i] = (padded_length[i] - dilated_window) / strides[i] + 1;
        if (window[i] != 1 || strides[i] != 1) {
            windowed.push_back(static_cast<int64_t>(i));
        }
    }

    Output<Node> y;
    // Cumulative sum: a single window spanning the whole dimension, padded by size - 1 on one side.
    bool cumsum = body == Body::Add && identity_init && windowed.size() == 1;
    if (cumsum) {
        const auto a = windowed[0];
        const int64_t n = length[a];
        cumsum = window[a] == n && strides[a] == 1 && window_dilations[a] == 1 && n > 1 &&
                 ((pads_begin[a] == n - 1 && pads_end[a] == 0) || (pads_begin[a] == 0 && pads_end[a] == n - 1));
        for (size_t i = 0; i < rank && cumsum; ++i) {
            cumsum = static_cast<int64_t>(i) == a || (pads_begin[i] == 0 && pads_end[i] == 0);
        }
    }
    if (cumsum) {
        const auto a = windowed[0];
        y = std::make_shared<v0::CumSum>(x, v0::Constant::create(element::i64, Shape{}, {a}), false, pads_end[a] > 0);
    } else {
        if (need_pad) {
            x = pad_with_init(x, pads_begin, pads_end, init);
        }
        const bool has_window = std::any_of(windowed.begin(), windowed.end(), [&](int64_t i) {
            return window[i] > 1;
        });
        const bool undilated = std::all_of(windowed.begin(), windowed.end(), [&](int64_t i) {
            return window[i] == 1 || window_dilations[i] == 1;
        });
        // MaxPool returns the lowest finite value for a window of -inf values, so float max/min with an infinite
        // (or unknown) init_value use the separable lowering if a window covers only padding or holes.
        bool infinite_fill = false;
        if (!is_bool && element_type.is_real() && (body == Body::Max || body == Body::Min)) {
            const auto init_constant = ov::util::get_constant_from_source(init);
            const bool finite_init = init_constant && std::isfinite(init_constant->cast_vector<double>()[0]);
            for (size_t i = 0; i < rank && !finite_init && !infinite_fill; ++i) {
                infinite_fill = length[i] >= 0 && has_fill_only_window(base_dilations[i],
                                                                       crop_begin[i],
                                                                       length[i],
                                                                       pads_begin[i],
                                                                       padded_length[i],
                                                                       window[i],
                                                                       strides[i],
                                                                       window_dilations[i],
                                                                       out_length[i]);
            }
        }
        const bool use_pool =
            element_type.is_real() && has_window && windowed.size() <= 3 &&
            (((body == Body::Max || body == Body::Min) && !infinite_fill) || (body == Body::Add && undilated));
        if (windowed.empty()) {
            y = x;
        } else {
            // [passive dims..., windowed dims...] -> [1, C, windowed dims...] with the passive dims folded into
            // the channel dimension (the NPU compiler mishandles some of these patterns with a batch > 1).
            std::vector<int64_t> perm;
            for (size_t i = 0; i < rank; ++i) {
                if (std::find(windowed.begin(), windowed.end(), static_cast<int64_t>(i)) == windowed.end()) {
                    perm.push_back(static_cast<int64_t>(i));
                }
            }
            const size_t num_passive = perm.size();
            perm.insert(perm.end(), windowed.begin(), windowed.end());
            std::vector<int64_t> identity_perm(rank);
            std::iota(identity_perm.begin(), identity_perm.end(), 0);
            Output<Node> t = x;
            if (perm != identity_perm) {
                t = std::make_shared<v1::Transpose>(x, i64_const(perm));
            }
            // A single pooled dimension is pooled as [1, C, 1, W]: the NPU compiler rejects some 1D pools.
            const bool pool_1d = use_pool && windowed.size() == 1;
            std::vector<int64_t> folded_shape{1, num_passive > 0 ? -1 : 1};
            if (pool_1d) {
                folded_shape.push_back(1);
            }
            for (const auto i : windowed) {
                folded_shape.push_back(padded_length[i]);
            }
            Output<Node> folded = std::make_shared<v1::Reshape>(t, i64_const(folded_shape), false);
            Output<Node> reduced;
            if (use_pool) {
                Shape kernel;
                Strides pool_strides, dilations;
                if (pool_1d) {
                    kernel.push_back(1);
                    pool_strides.push_back(1);
                    dilations.push_back(1);
                }
                int64_t window_size = 1;
                for (const auto i : windowed) {
                    kernel.push_back(static_cast<size_t>(window[i]));
                    pool_strides.push_back(static_cast<size_t>(strides[i]));
                    dilations.push_back(static_cast<size_t>(window[i] == 1 ? 1 : window_dilations[i]));
                    window_size *= window[i];
                }
                if (body == Body::Min) {
                    folded = std::make_shared<v0::Negative>(folded);
                }
                const Shape zero_pads(kernel.size(), 0);
                if (body == Body::Add) {
                    if (windowed.size() == 3) {
                        // Sums are separable: pool [1, C * D, H, W] over (H, W), then [1, C, D, H' * W'] over D. The
                        // NPU compiler fails on 3D AvgPool followed by other operations.
                        const auto d = padded_length[windowed[0]];
                        const auto hw_out = out_length[windowed[1]] * out_length[windowed[2]];
                        auto hw_input = std::make_shared<v1::Reshape>(
                            folded,
                            i64_const({1, -1, padded_length[windowed[1]], padded_length[windowed[2]]}),
                            false);
                        auto hw = std::make_shared<v1::AvgPool>(hw_input,
                                                                Strides{pool_strides[1], pool_strides[2]},
                                                                Shape{0, 0},
                                                                Shape{0, 0},
                                                                Shape{kernel[1], kernel[2]},
                                                                false,
                                                                RoundingType::FLOOR,
                                                                PadType::EXPLICIT);
                        auto d_input = std::make_shared<v1::Reshape>(hw, i64_const({1, -1, d, hw_out}), false);
                        reduced = std::make_shared<v1::AvgPool>(d_input,
                                                                Strides{pool_strides[0], 1},
                                                                Shape{0, 0},
                                                                Shape{0, 0},
                                                                Shape{kernel[0], 1},
                                                                false,
                                                                RoundingType::FLOOR,
                                                                PadType::EXPLICIT);
                    } else {
                        reduced = std::make_shared<v1::AvgPool>(folded,
                                                                pool_strides,
                                                                zero_pads,
                                                                zero_pads,
                                                                kernel,
                                                                false,
                                                                RoundingType::FLOOR,
                                                                PadType::EXPLICIT);
                    }
                    reduced = std::make_shared<v1::Multiply>(
                        reduced,
                        v0::Constant::create(element_type, Shape{}, {static_cast<double>(window_size)}));
                } else {
                    reduced = std::make_shared<v8::MaxPool>(folded,
                                                            pool_strides,
                                                            dilations,
                                                            zero_pads,
                                                            zero_pads,
                                                            kernel,
                                                            RoundingType::FLOOR,
                                                            PadType::EXPLICIT)
                                  ->output(0);
                    if (body == Body::Min) {
                        reduced = std::make_shared<v0::Negative>(reduced);
                    }
                }
            } else {
                // Windows are separable: reduce one windowed dimension after the other.
                reduced = folded;
                for (size_t k = 0; k < windowed.size(); ++k) {
                    const auto i = windowed[k];
                    reduced = reduce_axis(body,
                                          reduced,
                                          static_cast<int64_t>(k + 2),
                                          padded_length[i],
                                          window[i],
                                          strides[i],
                                          window_dilations[i]);
                }
            }
            std::vector<int64_t> source_axes(rank, -1), values(rank, 0);
            for (size_t i = 0; i < num_passive; ++i) {
                source_axes[i] = static_cast<int64_t>(i);
            }
            for (size_t i = 0; i < windowed.size(); ++i) {
                values[num_passive + i] = out_length[windowed[i]];
            }
            y = std::make_shared<v1::Reshape>(reduced, build_shape(t, source_axes, values), false);
            if (perm != identity_perm) {
                std::vector<int64_t> inverse(rank);
                for (size_t i = 0; i < rank; ++i) {
                    inverse[perm[i]] = static_cast<int64_t>(i);
                }
                y = std::make_shared<v1::Transpose>(y, i64_const(inverse));
            }
        }
    }

    if (!identity_init) {
        y = combine(body, y, init);
    }
    if (compute_type != input_type) {
        if (!is_bool && (body == Body::Add || body == Body::Mul)) {
            // Sums and products of 8/16-bit integers wrap around like in the input type: keep the low bits
            // (two's complement for signed types) so that the conversion back is exact.
            const auto bits = input_type.bitwidth();
            const auto mask = v0::Constant::create(element::i32, Shape{}, {(int64_t{1} << bits) - 1});
            if (input_type.is_signed()) {
                const auto half = v0::Constant::create(element::i32, Shape{}, {int64_t{1} << (bits - 1)});
                y = std::make_shared<v1::Subtract>(
                    std::make_shared<v13::BitwiseAnd>(std::make_shared<v1::Add>(y, half), mask),
                    half);
            } else {
                y = std::make_shared<v13::BitwiseAnd>(y, mask);
            }
        }
        y = std::make_shared<v0::Convert>(y, input_type);
    }
    if (y.get_node() != input.get_node()) {
        y.get_node()->set_friendly_name(node.get_name());
    }
    return {y};
}

}  // namespace ov::frontend::tensorflow_lite::op
