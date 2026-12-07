// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "integer_decompression_zero_point.hpp"

#include <cmath>
#include <memory>
#include <vector>

#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/pp.hpp"

namespace ov::intel_gpu {

namespace {

bool is_unsigned_compressed(const ov::element::Type& type) {
    return type == ov::element::u2 || type == ov::element::u4 || type == ov::element::u8;
}

// Values of a float constant, or empty if it is not a float constant.
std::vector<double> float_values(const std::shared_ptr<ov::Node>& node) {
    auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node);
    if (!constant || !constant->get_element_type().is_real()) {
        return {};
    }
    return constant->cast_vector<double>();
}

}  // namespace

NarrowDecompressionZeroPoint::NarrowDecompressionZeroPoint() {
    using namespace ov::op;
    using namespace ov::pass::pattern;

    auto weights_m = wrap_type<v0::Constant>([](const ov::Output<ov::Node>& output) {
        return is_unsigned_compressed(output.get_element_type());
    });
    auto weights_convert_m = wrap_type<v0::Convert>({weights_m});
    auto zp_m = wrap_type<v0::Constant>();
    auto zp_convert_m = optional<v0::Convert>({zp_m});
    auto subtract_m = wrap_type<v1::Subtract>({weights_convert_m, zp_convert_m});

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto subtract = pattern_map.at(subtract_m).get_node_shared_ptr();
        if (transformation_callback(subtract)) {
            return false;
        }
        const auto weights_type = pattern_map.at(weights_m).get_element_type();
        auto zp = pattern_map.at(zp_m).get_node_shared_ptr();
        const auto values = float_values(zp);
        if (values.empty()) {
            return false;  // already an integer zero point, or not a constant
        }
        const double max_code = static_cast<double>((1u << weights_type.bitwidth()) - 1);
        for (double value : values) {
            if (value != std::nearbyint(value) || value < 0.0 || value > max_code) {
                return false;
            }
        }

        std::vector<uint8_t> codes(values.begin(), values.end());
        auto zp_u8 = std::make_shared<v0::Constant>(ov::element::u8, zp->get_output_shape(0), codes);
        auto zp_cvt = std::make_shared<v0::Convert>(zp_u8, subtract->get_input_element_type(0));
        zp_u8->set_friendly_name(zp->get_friendly_name() + "/u8");
        zp_cvt->set_friendly_name(zp->get_friendly_name() + "/u8/convert");
        ov::copy_runtime_info(zp, {zp_u8, zp_cvt});
        subtract->input(1).replace_source_output(zp_cvt);
        return true;
    };

    auto m = std::make_shared<Matcher>(subtract_m, "NarrowDecompressionZeroPoint");
    this->register_matcher(m, callback);
}

ConvertHalfIntegerZeroPointToCorrection::ConvertHalfIntegerZeroPointToCorrection() {
    using namespace ov::op;
    using namespace ov::pass::pattern;

    auto weights_m = wrap_type<v0::Constant>(type_matches(ov::element::u2));
    auto weights_convert_m = wrap_type<v0::Convert>({weights_m});
    auto zp_m = wrap_type<v0::Constant>();
    auto zp_convert_m = optional<v0::Convert>({zp_m});
    auto subtract_m = wrap_type<v1::Subtract>({weights_convert_m, zp_convert_m}, consumers_count(1));
    auto scale_m = wrap_type<v0::Constant>();
    auto scale_convert_m = optional<v0::Convert>({scale_m});
    auto multiply_m = wrap_type<v1::Multiply>({subtract_m, scale_convert_m}, consumers_count(1));
    auto weights_out_m = optional<v0::Convert>({multiply_m});
    auto matmul_m = wrap_type<v0::MatMul>({any_input(), weights_out_m});

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto matmul = ov::as_type_ptr<v0::MatMul>(pattern_map.at(matmul_m).get_node_shared_ptr());
        if (!matmul || transformation_callback(matmul) || matmul->get_transpose_a()) {
            return false;
        }

        // One half-integer zero point z for the whole tensor.
        const auto zp_values = float_values(pattern_map.at(zp_m).get_node_shared_ptr());
        if (zp_values.empty()) {
            return false;
        }
        const double z = zp_values.front();
        for (double value : zp_values) {
            if (value != z) {
                return false;
            }
        }
        const double z_int = std::ceil(z);
        if (2.0 * z != std::nearbyint(2.0 * z) || z == z_int || z_int < 0.0 || z_int > 3.0) {
            return false;
        }

        // 2-D weights; N is the output-channel count, on the axis the MatMul does not reduce.
        const auto& weights_shape = pattern_map.at(weights_m).get_shape();
        if (weights_shape.size() != 2) {
            return false;
        }
        const bool transpose_b = matmul->get_transpose_b();
        const size_t n_axis = transpose_b ? 0 : 1;
        const size_t k_axis = transpose_b ? 1 : 0;
        const size_t n = weights_shape[n_axis];
        const auto& x = matmul->input_value(0);
        if (x.get_partial_shape().rank().is_dynamic() || x.get_partial_shape()[x.get_partial_shape().rank().get_length() - 1] !=
                                                             static_cast<int64_t>(weights_shape[k_axis])) {
            return false;
        }

        // Per-tensor or per-output-channel scale.
        auto scale = pattern_map.at(scale_m).get_node_shared_ptr();
        const auto scale_values = float_values(scale);
        const auto& scale_shape = scale->get_output_shape(0);
        std::vector<double> per_channel(n);
        if (scale_values.size() == 1) {
            std::fill(per_channel.begin(), per_channel.end(), scale_values.front());
        } else if (scale_values.size() == n && scale_shape.size() == 2 && scale_shape[n_axis] == n) {
            per_channel = scale_values;
        } else {
            return false;
        }

        // Integer zero point ceil(z); the fast-path narrowing pass turns it into u8.
        auto zp = pattern_map.at(zp_m).get_node_shared_ptr();
        auto zp_int = std::make_shared<v0::Constant>(ov::element::u8, zp->get_output_shape(0),
                                                     std::vector<uint8_t>(shape_size(zp->get_output_shape(0)),
                                                                          static_cast<uint8_t>(z_int)));
        auto subtract = pattern_map.at(subtract_m).get_node_shared_ptr();
        auto zp_cvt = std::make_shared<v0::Convert>(zp_int, subtract->get_input_element_type(0));
        ov::copy_runtime_info(zp, {zp_int, zp_cvt});
        subtract->input(1).replace_source_output(zp_cvt);

        // Correction (ceil(z) - z) * s * sum_k(x), added to the MatMul output.
        const auto out_type = matmul->get_output_element_type(0);
        std::vector<double> correction(n);
        for (size_t i = 0; i < n; ++i) {
            correction[i] = (z_int - z) * per_channel[i];
        }
        auto axis = v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto x_sum = std::make_shared<v1::ReduceSum>(x, axis, true);
        auto correction_const = v0::Constant::create(out_type, ov::Shape{n}, correction);
        auto fixup = std::make_shared<v1::Multiply>(x_sum, correction_const);
        auto add = std::make_shared<v1::Add>(matmul, fixup);
        x_sum->set_friendly_name(matmul->get_friendly_name() + "/zp_correction/sum");
        fixup->set_friendly_name(matmul->get_friendly_name() + "/zp_correction/scale");
        add->set_friendly_name(matmul->get_friendly_name());
        matmul->set_friendly_name(matmul->get_friendly_name() + "/uncorrected");
        ov::copy_runtime_info(matmul, {x_sum, correction_const, fixup, add});

        for (auto& target : matmul->output(0).get_target_inputs()) {
            if (target.get_node() != add.get()) {
                target.replace_source_output(add);
            }
        }
        return true;
    };

    auto m = std::make_shared<Matcher>(matmul_m, "ConvertHalfIntegerZeroPointToCorrection");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu
