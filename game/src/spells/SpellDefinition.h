//
// All Rights Reserved by Lauro Schmeiser
//

#pragma once

#include "SpellEffect.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace gl3 {
    enum class SpellCastMode { Standard, Continuous, Focused };
    enum class SpellShape { Sphere, Wall, Platform, Cube, Cylinder };
    enum class SpellMotion { Static, Projectile, Orbit };
    enum class SpellPattern { Single, Multicast, Mirror, Sequence };
    enum class SpellState { Adaptive, Solid, Fluid, Dense, Viscous };
    enum class SpellTrigger { None, Timer, Bounces, Destruct };
    enum class SpellReaction { None, Explosion, Cast, Convert };

    struct SpellDefinition {
        SpellCastMode castMode = SpellCastMode::Standard;
        SpellShape shape = SpellShape::Sphere;
        SpellMotion motion = SpellMotion::Projectile;
        SpellPattern pattern = SpellPattern::Single;
        SpellState state = SpellState::Adaptive;
        SpellTrigger trigger = SpellTrigger::None;
        SpellReaction reaction = SpellReaction::None;

        std::array<bool, 10> materials{{
                                               true, true, true, true, true,
                                               true, true, true, true, true
                                       }};

        float massBias = 0.0f;
        float scale = 0.5f;
        int copies = 3;
        float delay = 1.0f;
        int bounces = 2;
    };

    using SpellcraftLoadout = std::array<SpellDefinition, 3>;

    struct ResolvedSpellDefinition {
        FormationParams formation;
        std::vector<uint64_t> excludedMaterials;
        float searchRadius = VOXEL_SIZE * CHUNK_SIZE * 3.0f;
        float strength = 3.0f;
        float launchSpeed = 0.0f;
        float materialCostScale = 1.0f;
        bool physicsEnabled = false;
        bool hasSourceMaterials = false;
        uint32_t allowedTypeMask = makeVoxelTypeMask({1, 2});
    };

    inline int spellVoxelLimit(float boundingRadius, float costScale) {
        const float voxelVolume =
                VOXEL_SIZE * VOXEL_SIZE * VOXEL_SIZE;

        const int base = static_cast<int>(
                std::pow(boundingRadius, 4.0f) / voxelVolume
        );

        const int limited = std::max(10, std::min(base, 350));

        return std::max(
                4,
                static_cast<int>(
                        limited * std::clamp(costScale, 0.05f, 1.0f)
                )
        );
    }

    inline ResolvedSpellDefinition resolveSpellDefinition(
            const SpellDefinition& definition,
            const glm::vec3& center,
            const glm::vec3& direction
    ) {
        ResolvedSpellDefinition result;

        const float radius = VOXEL_SIZE *
                             (1.0f + 2.0f * std::clamp(definition.scale, 0.0f, 1.0f));

        const glm::vec3 forward =
                glm::dot(direction, direction) > 0.000001f
                ? glm::normalize(direction)
                : glm::vec3(0, 0, -1);

        switch (definition.shape) {
            case SpellShape::Sphere:
                result.formation = FormationParams::Sphere(center, radius);
                break;

            case SpellShape::Wall:
                result.formation = FormationParams::Wall(
                        center,
                        forward,
                        radius * 2.0f,
                        radius * 1.5f,
                        radius * 0.35f
                );
                break;

            case SpellShape::Platform:
                result.formation = FormationParams::Platform(
                        center,
                        glm::vec3(0, 0, 1),
                        radius * 2.0f,
                        radius * 2.0f,
                        radius * 0.35f
                );
                break;

            case SpellShape::Cube:
                result.formation = FormationParams::Cube(
                        center,
                        glm::vec3(radius * 2.0f)
                );
                break;

            case SpellShape::Cylinder:
                result.formation = FormationParams::Cylinder(
                        center,
                        radius,
                        radius * 2.0f
                );
                break;
        }

        result.physicsEnabled =
                definition.motion == SpellMotion::Projectile;

        result.launchSpeed = result.physicsEnabled
                             ? result.strength * 120.0f * VOXEL_SIZE
                             : 0.0f;

        for (std::size_t i = 0; i < definition.materials.size(); ++i) {
            if (definition.materials[i]) {
                result.hasSourceMaterials = true;
            } else {
                result.excludedMaterials.push_back(i);
                result.excludedMaterials.push_back(i + 10);
            }
        }

        return result;
    }
}