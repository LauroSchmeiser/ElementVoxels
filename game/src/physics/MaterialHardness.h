//
// All Rights Reserved by Lauro Schmeiser
//

#pragma once

#include <array>
#include <cstdint>
#include <optional>

namespace gl3 {

    inline std::optional<float> materialHardness(std::uint32_t material) {
        static constexpr std::array<float, 10> hardness = {
                4.0f, 1.5f, 0.8f, 5.0f, 8.0f,
                2.5f, 6.0f, 1.0f, 0.7f, 3.0f
        };

        if (material >= hardness.size()) {
            return std::nullopt;
        }

        return hardness[material];
    }

}