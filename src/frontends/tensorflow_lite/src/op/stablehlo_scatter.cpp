// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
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
#include "openvino/op/broadcast.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/pad.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_logical_and.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/scatter_nd_update.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "utils.hpp"

using namespace ov::op;

namespace ov::frontend::tensorflow_lite::op {

namespace {

using Reduction = v12::ScatterElementsUpdate::Reduction;

// Index arithmetic is done in i32. Before window offsets are added, start indices are clamped to
// +-kIndexLimit: operand and window sizes are below kIndexLimit, so out-of-bounds starts stay out of
// bounds and start + offset cannot overflow.
constexpr int64_t kIndexLimit = int64_t{1} << 30;

std::shared_ptr<v0::Constant> i32_const(const std::vector<int64_t>& values) {
    return v0::Constant::create(element::i32, Shape{values.size()}, values);
}

std::shared_ptr<v0::Constant> i64_const(const std::vector<int64_t>& values) {
    return v0::Constant::create(element::i64, Shape{values.size()}, values);
}

bool contains(const std::vector<int64_t>& dims, int64_t dim) {
    return std::find(dims.begin(), dims.end(), dim) != dims.end();
}

void check_dims(const std::vector<int64_t>& dims, int64_t bound, bool sorted, const char* name) {
    for (size_t i = 0; i < dims.size(); ++i) {
        FRONT_END_OP_CONVERSION_CHECK(dims[i] >= 0 && dims[i] < bound,
                                      "STABLEHLO_SCATTER: ",
                                      name,
                                      " entry ",
                                      dims[i],
                                      " is out of range [0, ",
                                      bound,
                                      ")");
        for (size_t k = 0; k < i; ++k) {
            FRONT_END_OP_CONVERSION_CHECK(dims[k] != dims[i], "STABLEHLO_SCATTER: ", name, " has duplicate entries");
            FRONT_END_OP_CONVERSION_CHECK(!sorted || dims[k] < dims[i], "STABLEHLO_SCATTER: ", name, " must be sorted");
        }
    }
}

}  // namespace

/// \brief Translate STABLEHLO_SCATTER (stablehlo.scatter).
/// Inputs: [operand, scatter_indices, updates]; scatter_indices is i32 or i64.
/// Options (BuiltinOptions2 StablehloScatterOptions): update_window_dims, inserted_window_dims,
/// scatter_dims_to_operand_dims, index_vector_dim and the update_computation region (a subgraph).
/// Supported regions: return the update (assignment), return the operand value (no-op), or a single
/// ADD/MUL/MAXIMUM/MINIMUM of (operand value, update value), as TFL or STABLEHLO_* builtins.
///
/// Every update element u writes operand[full_start(u) + full_window(u)], where full_start scatters the
/// index vector of u into the operand dims listed in scatter_dims_to_operand_dims and full_window maps the
/// window coordinates of u to the operand dims that are not in inserted_window_dims. As in the TFLite
/// kernel (and the StableHLO reference interpreter), elements whose target is out of bounds are skipped.
///
/// Lowering: the operand dims are split into `depth` leading dims, addressed by explicit index vectors,
/// and trailing dims that every update window covers completely, which are left to the slice part of
/// ScatterNDUpdate. Every scatter index row is expanded over the window positions of the leading dims, so
/// the index tensor has shape [batch..., leading window..., depth]. For the common patterns, such as
/// JAX x.at[i].set(v) on leading axes, no expansion is needed and every index row writes a whole slice.
/// - assignment: ScatterNDUpdate-3;
/// - ADD/MUL/MAXIMUM/MINIMUM: ScatterElementsUpdate-12 with a reduction on a 2-D view of the operand
///   ([leading dims, trailing dims]), indexed by the linearized leading position.
/// ScatterNDUpdate-15 is not used because the NPU compiler rejects it.
/// Unless the indices fold to in-bounds constants, the operand is padded by one slice along axis 0,
/// out-of-bounds index rows are redirected into that slice and it is sliced off after the scatter.
OutputVector stablehlo_scatter(const ov::frontend::tensorflow_lite::NodeContext& node) {
    FRONT_END_OP_CONVERSION_CHECK(node.get_input_size() == 3,
                                  "STABLEHLO_SCATTER: only the single-operand form (operand, scatter_indices, "
                                  "updates) is supported, got ",
                                  node.get_input_size(),
                                  " inputs");
    auto operand = node.get_input(0);
    auto indices = node.get_input(1);
    auto updates = node.get_input(2);

    const auto region_any = node.get_attribute_as_any("update_computation");
    FRONT_END_OP_CONVERSION_CHECK(!region_any.empty(),
                                  "STABLEHLO_SCATTER: update_computation_subgraph_index is missing");
    const auto region = region_any.as<std::string>();
    Reduction reduction = Reduction::NONE;
    if (region == "ADD") {
        reduction = Reduction::SUM;
    } else if (region == "MUL") {
        reduction = Reduction::PROD;
    } else if (region == "MAX") {
        reduction = Reduction::MAX;
    } else if (region == "MIN") {
        reduction = Reduction::MIN;
    } else {
        FRONT_END_OP_CONVERSION_CHECK(region == "ASSIGN" || region == "KEEP",
                                      "STABLEHLO_SCATTER: unsupported update_computation region (",
                                      region,
                                      "). Supported regions return the update value or apply one ADD, MULTIPLY, "
                                      "MAXIMUM or MINIMUM to (operand value, update value)");
    }

    const auto uwd = node.get_attribute<std::vector<int64_t>>("update_window_dims");
    const auto iwd = node.get_attribute<std::vector<int64_t>>("inserted_window_dims");
    const auto sdod = node.get_attribute<std::vector<int64_t>>("scatter_dims_to_operand_dims");
    const auto ivd = node.get_attribute<int64_t>("index_vector_dim");

    const auto data_type = operand.get_element_type();
    FRONT_END_OP_CONVERSION_CHECK(updates.get_element_type() == data_type,
                                  "STABLEHLO_SCATTER: operand and updates element types differ: ",
                                  data_type,
                                  " vs ",
                                  updates.get_element_type());
    const auto index_type = indices.get_element_type();
    FRONT_END_OP_CONVERSION_CHECK(index_type == element::i32 || index_type == element::i64,
                                  "STABLEHLO_SCATTER: scatter_indices must be i32 or i64, got ",
                                  index_type);

    const auto& data_pshape = operand.get_partial_shape();
    const auto& indices_pshape = indices.get_partial_shape();
    const auto& updates_pshape = updates.get_partial_shape();
    FRONT_END_OP_CONVERSION_CHECK(data_pshape.is_static(),
                                  "STABLEHLO_SCATTER: the operand must have a static shape, got ",
                                  data_pshape);
    FRONT_END_OP_CONVERSION_CHECK(indices_pshape.rank().is_static() && updates_pshape.rank().is_static(),
                                  "STABLEHLO_SCATTER: scatter_indices and updates must have static ranks");
    const auto data_shape = data_pshape.to_shape();
    const auto rank = static_cast<int64_t>(data_shape.size());
    const auto indices_rank = indices_pshape.rank().get_length();
    const auto updates_rank = updates_pshape.rank().get_length();
    const auto num_index = static_cast<int64_t>(sdod.size());

    check_dims(uwd, updates_rank, true, "update_window_dims");
    check_dims(iwd, rank, true, "inserted_window_dims");
    check_dims(sdod, rank, false, "scatter_dims_to_operand_dims");
    FRONT_END_OP_CONVERSION_CHECK(static_cast<int64_t>(uwd.size() + iwd.size()) == rank,
                                  "STABLEHLO_SCATTER: size(update_window_dims) + size(inserted_window_dims) must equal "
                                  "the operand rank ",
                                  rank);
    FRONT_END_OP_CONVERSION_CHECK(ivd >= 0 && ivd <= indices_rank,
                                  "STABLEHLO_SCATTER: index_vector_dim ",
                                  ivd,
                                  " is out of range [0, ",
                                  indices_rank,
                                  "]");
    FRONT_END_OP_CONVERSION_CHECK(num_index > 0,
                                  "STABLEHLO_SCATTER: empty scatter_dims_to_operand_dims is not supported");
    const auto index_vector_size = ivd < indices_rank ? indices_pshape[ivd] : Dimension(1);
    FRONT_END_OP_CONVERSION_CHECK(index_vector_size.compatible(num_index),
                                  "STABLEHLO_SCATTER: index vector size ",
                                  index_vector_size,
                                  " does not match size(scatter_dims_to_operand_dims) = ",
                                  num_index);
    const int64_t num_batch = indices_rank - (ivd < indices_rank ? 1 : 0);
    FRONT_END_OP_CONVERSION_CHECK(updates_rank == num_batch + static_cast<int64_t>(uwd.size()),
                                  "STABLEHLO_SCATTER: updates rank ",
                                  updates_rank,
                                  " does not match the ",
                                  num_batch,
                                  " scatter dims plus ",
                                  uwd.size(),
                                  " update window dims");

    if (region == "KEEP" || shape_size(data_shape) == 0 ||
        (updates_pshape.is_static() && shape_size(updates_pshape.to_shape()) == 0)) {
        return {operand};
    }

    // Window size and window axis (position in update_window_dims) of every operand dim.
    std::vector<int64_t> window(rank, 1), window_axis(rank, -1);
    for (int64_t d = 0, j = 0; d < rank; ++d) {
        FRONT_END_OP_CONVERSION_CHECK(static_cast<int64_t>(data_shape[d]) < kIndexLimit,
                                      "STABLEHLO_SCATTER: operand dimensions of 2^30 or more are not supported");
        if (contains(iwd, d))
            continue;
        const auto& dim = updates_pshape[uwd[j]];
        FRONT_END_OP_CONVERSION_CHECK(dim.is_static() && dim.get_length() < kIndexLimit,
                                      "STABLEHLO_SCATTER: update window dims must be static and smaller than 2^30");
        window[d] = dim.get_length();
        window_axis[d] = j++;
    }

    // Trailing operand dims that are not indexed and that every window covers completely need no index.
    int64_t depth = rank;
    while (depth > 0 && !contains(sdod, depth - 1) && window_axis[depth - 1] >= 0 &&
           window[depth - 1] == static_cast<int64_t>(data_shape[depth - 1])) {
        --depth;
    }
    // Window axes of the leading dims come first in update_window_dims.
    std::vector<int64_t> lead_window_shape;
    for (int64_t d = 0; d < depth; ++d) {
        if (window_axis[d] >= 0)
            lead_window_shape.push_back(window[d]);
    }
    const auto num_lead_windows = static_cast<int64_t>(lead_window_shape.size());

    // Updates: [scatter dims..., window dims...].
    std::vector<int64_t> updates_perm;
    for (int64_t d = 0; d < updates_rank; ++d) {
        if (!contains(uwd, d))
            updates_perm.push_back(d);
    }
    updates_perm.insert(updates_perm.end(), uwd.begin(), uwd.end());
    std::vector<int64_t> identity_perm(updates_rank);
    std::iota(identity_perm.begin(), identity_perm.end(), 0);
    if (updates_perm != identity_perm) {
        updates = std::make_shared<v1::Transpose>(updates, i64_const(updates_perm));
    }

    // Indices: [scatter dims..., index vector] in i32. i64 indices are narrowed; values outside the i32
    // range are not supported.
    if (ivd == indices_rank) {
        indices = std::make_shared<v0::Unsqueeze>(indices, i64_const({indices_rank}));
    } else if (ivd != indices_rank - 1) {
        std::vector<int64_t> perm;
        for (int64_t d = 0; d < indices_rank; ++d) {
            if (d != ivd)
                perm.push_back(d);
        }
        perm.push_back(ivd);
        indices = std::make_shared<v1::Transpose>(indices, i64_const(perm));
    }
    if (index_type != element::i32) {
        indices = std::make_shared<v0::Convert>(indices, element::i32);
    }

    // Start position in the leading operand dims: [scatter dims..., depth].
    Output<Node> start = indices;
    std::vector<int64_t> select(depth, 0), mask(depth, 0);
    bool direct = num_index == depth;
    for (int64_t k = 0; k < num_index; ++k) {
        select[sdod[k]] = k;
        mask[sdod[k]] = 1;
        direct = direct && sdod[k] == k;
    }
    if (!direct) {
        start = std::make_shared<v8::Gather>(start, i32_const(select), i32_const({-1}), 0);
        if (num_index < depth) {
            start = std::make_shared<v1::Multiply>(start, i32_const(mask));
        }
    }

    // Expand every start position over the window positions of the leading dims:
    // [scatter dims..., leading window dims..., depth].
    Output<Node> full_index = start;
    if (num_lead_windows > 0) {
        std::vector<int64_t> axes(num_lead_windows);
        std::iota(axes.begin(), axes.end(), num_batch);
        full_index = std::make_shared<v0::Clamp>(full_index,
                                                 static_cast<double>(-kIndexLimit),
                                                 static_cast<double>(kIndexLimit));
        full_index = std::make_shared<v0::Unsqueeze>(full_index, i64_const(axes));
        const auto lead_window_shape_const = i64_const(lead_window_shape);
        const auto zero = v0::Constant::create(element::i32, Shape{}, {0});
        const auto one = v0::Constant::create(element::i32, Shape{}, {1});
        OutputVector offsets;
        for (int64_t d = 0; d < depth; ++d) {
            Output<Node> offset = zero;
            if (window_axis[d] >= 0) {
                std::vector<int64_t> range_shape(num_lead_windows, 1);
                range_shape[window_axis[d]] = window[d];
                auto range = std::make_shared<v4::Range>(zero,
                                                         v0::Constant::create(element::i32, Shape{}, {window[d]}),
                                                         one,
                                                         element::i32)
                                 ->output(0);
                offset = std::make_shared<v1::Reshape>(range, i64_const(range_shape), false);
            }
            offset = std::make_shared<v3::Broadcast>(offset, lead_window_shape_const);
            offsets.push_back(std::make_shared<v0::Unsqueeze>(offset, i64_const({-1})));
        }
        full_index = std::make_shared<v1::Add>(full_index, std::make_shared<v0::Concat>(offsets, -1));
    }

    // In-bounds mask per index row: [scatter dims..., leading window dims...]. Trailing dims are always
    // in bounds, so this is exact per element. No guard is needed if it folds to all-true constants.
    std::vector<int64_t> lead_dims(data_shape.begin(), data_shape.begin() + depth);
    const auto in_bounds =
        std::make_shared<v1::LogicalAnd>(std::make_shared<v1::GreaterEqual>(full_index, i32_const({0})),
                                         std::make_shared<v1::Less>(full_index, i32_const(lead_dims)));
    const auto valid = std::make_shared<v1::ReduceLogicalAnd>(in_bounds, i64_const({-1}), false);
    bool guard = true;
    if (const auto valid_const = ov::util::get_constant_from_source(valid)) {
        const auto values = valid_const->cast_vector<int32_t>();
        guard = !std::all_of(values.begin(), values.end(), [](int32_t v) {
            return v != 0;
        });
    }

    // StableHLO add/mul/max/min on booleans are or/and/or/and: use MAX/MIN on 0/1 values, which are exact
    // in f32 (f32 reductions are supported by the ScatterElementsUpdate kernels of all plugins).
    const bool bool_reduction = reduction != Reduction::NONE && data_type == element::boolean;
    Output<Node> data = operand;
    if (bool_reduction) {
        reduction = (reduction == Reduction::SUM || reduction == Reduction::MAX) ? Reduction::MAX : Reduction::MIN;
        data = std::make_shared<v0::Convert>(data, element::f32);
        updates = std::make_shared<v0::Convert>(updates, element::f32);
    }
    // Out-of-bounds rows are redirected into one extra slice appended to the operand along axis 0, which
    // is sliced off after the scatter.
    std::vector<int64_t> data_dims(data_shape.begin(), data_shape.end());
    if (guard) {
        std::vector<int64_t> pads_end(rank, 0), trash(depth, 0);
        pads_end[0] = 1;
        trash[0] = data_dims[0]++;
        data = std::make_shared<v12::Pad>(data,
                                          i64_const(std::vector<int64_t>(rank, 0)),
                                          i64_const(pads_end),
                                          PadMode::CONSTANT);
        full_index = std::make_shared<v1::Select>(std::make_shared<v0::Unsqueeze>(valid, i64_const({-1})),
                                                  full_index,
                                                  i32_const(trash));
    }

    Output<Node> result;
    if (reduction == Reduction::NONE) {
        result = std::make_shared<v3::ScatterNDUpdate>(data, full_index, updates);
    } else {
        // Scatter rows of the 2-D view [leading dims, trailing dims], indexed by the linear leading position.
        int64_t lead_size = 1, trailing_size = 1;
        std::vector<int64_t> strides(depth, 1);
        for (int64_t d = depth - 1; d >= 0; --d) {
            strides[d] = lead_size;
            lead_size *= data_dims[d];
            FRONT_END_OP_CONVERSION_CHECK(lead_size <= std::numeric_limits<int32_t>::max(),
                                          "STABLEHLO_SCATTER: too many indexed operand elements for a reduction");
        }
        for (int64_t d = depth; d < rank; ++d) {
            trailing_size *= data_dims[d];
        }
        Output<Node> rows = full_index;
        if (depth > 1) {
            rows = std::make_shared<v1::ReduceSum>(std::make_shared<v1::Multiply>(full_index, i32_const(strides)),
                                                   i64_const({-1}),
                                                   true);
        }
        const auto data_2d = std::make_shared<v1::Reshape>(data, i64_const({lead_size, trailing_size}), false);
        const auto updates_2d = std::make_shared<v1::Reshape>(updates, i64_const({-1, trailing_size}), false);
        const auto rows_2d = std::make_shared<v1::Reshape>(rows, i64_const({-1, 1}), false);
        const auto indices_2d =
            std::make_shared<v3::Broadcast>(rows_2d, std::make_shared<v3::ShapeOf>(updates_2d, element::i64));
        const auto scattered = std::make_shared<v12::ScatterElementsUpdate>(data_2d,
                                                                            indices_2d,
                                                                            updates_2d,
                                                                            i64_const({0}),
                                                                            reduction,
                                                                            true);
        result = std::make_shared<v1::Reshape>(scattered, i64_const(data_dims), false);
    }
    if (guard) {
        result = std::make_shared<v8::Slice>(result,
                                             i64_const({0}),
                                             i64_const({static_cast<int64_t>(data_shape[0])}),
                                             i64_const({1}),
                                             i64_const({0}));
    }
    if (bool_reduction) {
        result = std::make_shared<v0::Convert>(result, element::boolean);
    }
    result.get_node()->set_friendly_name(node.get_name());
    return {result};
}

}  // namespace ov::frontend::tensorflow_lite::op
