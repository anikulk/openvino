// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "op_translation_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scatter_nd_update.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "utils.hpp"

using namespace std;

namespace ov::frontend::tensorflow_lite::op {

/// \brief Translate DYNAMIC_UPDATE_SLICE.
/// Inputs: [operand, update, start_indices], start_indices is 1-D (i32 or i64)
/// with one entry per operand dimension. Writes `update` into `operand` at the
/// start position.
/// Lowered to ScatterNDUpdate with indices covering only the update window, so
/// the index tensor scales with the update rather than with the operand.
/// Trailing axes that the update spans completely are handled by the slice form
/// of ScatterNDUpdate, which keeps the index tensor small: e.g. writing an update
/// of shape [1,8,1,128] into an operand of shape [1,8,S,128] needs indices of
/// shape [1,8,1,3].
OutputVector dynamic_update_slice(const ov::frontend::tensorflow_lite::NodeContext& node) {
    FRONT_END_GENERAL_CHECK(node.get_input_size() == 3,
                            "DYNAMIC_UPDATE_SLICE expects 3 inputs, got ",
                            node.get_input_size());
    auto data = node.get_input(0);
    auto update = node.get_input(1);
    const auto& data_pshape = data.get_partial_shape();
    const auto& update_pshape = update.get_partial_shape();
    FRONT_END_OP_CONVERSION_CHECK(data_pshape.rank().is_static(),
                                  "DYNAMIC_UPDATE_SLICE requires an operand of static rank");
    const auto rank = data_pshape.rank().get_length();

    // Number of leading axes that need explicit indices: trailing axes where the
    // update covers the whole (static) operand dimension need none.
    int64_t index_depth = rank;
    while (index_depth > 0 && update_pshape.rank().is_static() && data_pshape[index_depth - 1].is_static() &&
           update_pshape[index_depth - 1].is_static() &&
           data_pshape[index_depth - 1] == update_pshape[index_depth - 1]) {
        --index_depth;
    }
    if (index_depth == 0) {
        // The update replaces the whole operand.
        return {update};
    }

    auto start = make_shared<ov::op::v0::Convert>(node.get_input(2), element::i32);
    auto data_shape = make_shared<ov::op::v3::ShapeOf>(data, element::i32);
    auto update_shape = make_shared<ov::op::v3::ShapeOf>(update, element::i32);
    auto zero = ov::op::v0::Constant::create(element::i32, Shape{}, {0});
    auto one = ov::op::v0::Constant::create(element::i32, Shape{}, {1});

    auto max_start = make_shared<ov::op::v1::Subtract>(data_shape, update_shape);
    auto clamped_start = make_shared<ov::op::v1::Minimum>(make_shared<ov::op::v1::Maximum>(start, zero), max_start);

    // Index tuples are clamped_start[:index_depth] plus the relative position inside the update window.
    auto start_prefix =
        make_shared<ov::op::v8::Slice>(clamped_start,
                                       ov::op::v0::Constant::create(element::i32, Shape{1}, {0}),
                                       ov::op::v0::Constant::create(element::i32, Shape{1}, {index_depth}),
                                       ov::op::v0::Constant::create(element::i32, Shape{1}, {1}));

    bool static_window = update_pshape.rank().is_static();
    for (int64_t i = 0; static_window && i < index_depth; ++i) {
        static_window = update_pshape[i].is_static();
    }
    ov::Output<ov::Node> relative;
    if (static_window) {
        // Relative positions as a constant of shape [u_0, ..., u_{k-1}, k], k = index_depth.
        Shape window(static_cast<size_t>(index_depth));
        for (int64_t i = 0; i < index_depth; ++i) {
            window[i] = static_cast<size_t>(update_pshape[i].get_length());
        }
        const size_t depth = static_cast<size_t>(index_depth);
        const size_t count = shape_size(window);
        std::vector<int32_t> grid(count * depth);
        std::vector<size_t> pos(depth, 0);
        for (size_t n = 0; n < count; ++n) {
            for (size_t i = 0; i < depth; ++i) {
                grid[n * depth + i] = static_cast<int32_t>(pos[i]);
            }
            for (size_t i = depth; i-- > 0;) {
                if (++pos[i] < window[i]) {
                    break;
                }
                pos[i] = 0;
            }
        }
        Shape grid_shape = window;
        grid_shape.push_back(depth);
        relative = ov::op::v0::Constant::create(element::i32, grid_shape, grid);
    } else {
        // Dynamic window: build the same grid from update_shape[:index_depth] at runtime.
        auto window_shape =
            make_shared<ov::op::v8::Slice>(update_shape,
                                           ov::op::v0::Constant::create(element::i32, Shape{1}, {0}),
                                           ov::op::v0::Constant::create(element::i32, Shape{1}, {index_depth}),
                                           ov::op::v0::Constant::create(element::i32, Shape{1}, {1}));
        OutputVector coords;
        for (int64_t i = 0; i < index_depth; ++i) {
            auto axis_i = ov::op::v0::Constant::create(element::i32, Shape{}, {i});
            auto dim_i = make_shared<ov::op::v8::Gather>(update_shape, axis_i, zero);
            auto range_i = make_shared<ov::op::v4::Range>(zero, dim_i, one, element::i32);
            std::vector<int32_t> axis_shape(static_cast<size_t>(index_depth), 1);
            axis_shape[static_cast<size_t>(i)] = -1;
            auto reshaped = make_shared<ov::op::v1::Reshape>(
                range_i,
                ov::op::v0::Constant::create(element::i32, Shape{axis_shape.size()}, axis_shape),
                false);
            auto broadcasted = make_shared<ov::op::v3::Broadcast>(reshaped, window_shape);
            coords.push_back(
                make_shared<ov::op::v0::Unsqueeze>(broadcasted,
                                                   ov::op::v0::Constant::create(element::i32, Shape{1}, {-1})));
        }
        relative = make_shared<ov::op::v0::Concat>(coords, -1);
    }
    auto indices = make_shared<ov::op::v1::Add>(relative, start_prefix);

    auto res = make_shared<ov::op::v3::ScatterNDUpdate>(data, indices, update);
    res->set_friendly_name(node.get_name());
    return res->outputs();
}

}  // namespace ov::frontend::tensorflow_lite::op
