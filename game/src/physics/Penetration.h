//
// All Rights Reserved by Lauro Schmeiser
//

#pragma once

#include "MaterialHardness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace gl3 {

    enum class PenetrationStatus {
        Passed,
        BlockedByHardness,
        Exhausted,
        UnknownMaterial
    };

    struct PenetrationResult {
        PenetrationStatus status;
        float distance;
        float remainingEnergy;
    };

    inline PenetrationResult evaluatePenetration(
            std::uint32_t attackerMaterial,
            std::uint32_t targetMaterial,
            float travelDistance,
            float energy,
            float hardnessBonus = 0.0f
    ) {
        if (!std::isfinite(travelDistance) || travelDistance < 0.0f ||
            !std::isfinite(energy) || energy < 0.0f) {
            throw std::invalid_argument(
                    "Invalid penetration distance or energy"
            );
        }

        const auto attacker = materialHardness(attackerMaterial);
        const auto target = materialHardness(targetMaterial);

        if (!attacker || !target) {
            return {PenetrationStatus::UnknownMaterial, 0.0f, energy};
        }

        if (*attacker + hardnessBonus <= *target) {   // only strictly softer material is pierced
            return {PenetrationStatus::BlockedByHardness, 0.0f, energy};
        }

        const float distance = std::min(
                travelDistance,
                energy / *target
        );

        const float remaining = std::max(
                0.0f,
                energy - distance * *target
        );

        return {
                distance < travelDistance
                ? PenetrationStatus::Exhausted
                : PenetrationStatus::Passed,
                distance,
                remaining
        };
    }

}