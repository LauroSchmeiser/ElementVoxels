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
    enum class OrbitCenter { Player, CastPoint };
    enum class SpellPattern { Single, Multicast, Mirror, Sequence };
    enum class SpellAlignment { Horizontal, Vertical };
    enum class SpellState { Adaptive, Solid, Fluid, Dense, Viscous };
    enum class SpellTrigger { None, Timer, Bounces, Destruct };
    enum class SpellReaction { None, Explosion, Cast, Convert };

    struct SpellDefinition {
        SpellCastMode castMode = SpellCastMode::Standard;
        SpellShape shape = SpellShape::Sphere;
        SpellMotion motion = SpellMotion::Projectile;
        OrbitCenter orbitCenter = OrbitCenter::Player;
        float orbitRange = 2.0f;
        SpellPattern pattern = SpellPattern::Single;
        SpellAlignment alignment = SpellAlignment::Horizontal;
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
        int copies = 1;
        glm::vec3 patternAxis = glm::vec3(1, 0, 0);
        std::vector<uint64_t> excludedMaterials;
        float searchRadius = VOXEL_SIZE * CHUNK_SIZE * 3.0f;
        float strength = 3.0f;
        float launchSpeed = 0.0f;
        float materialCostScale = 1.0f;
        bool physicsEnabled = false;
        bool hasSourceMaterials = false;
        uint32_t allowedTypeMask = makeVoxelTypeMask({1, 2});
        bool orbitEnabled = false;
        bool orbitFollowsPlayer = false;
        float orbitRange = 2.0f;
        glm::vec3 orbitAnchor = glm::vec3(0.0f);
        glm::vec3 orbitUp = glm::vec3(0, 1, 0);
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

    inline void clampFormationSize(FormationParams& form) {
        switch (form.type) {
            case FormationType::SPHERE:
                form.radius = std::max(form.radius, 1.5f * VOXEL_SIZE);
                break;

            case FormationType::WALL:
                form.sizeX = std::max(form.sizeX, 4.0f * VOXEL_SIZE);
                form.sizeY = std::max(form.sizeY, 3.0f * VOXEL_SIZE);
                form.sizeZ = std::max(form.sizeZ, 2.0f * VOXEL_SIZE);
                break;

            case FormationType::PLATFORM:
                form.sizeX = std::max(form.sizeX, 4.0f * VOXEL_SIZE);
                form.sizeY = std::max(form.sizeY, 2.0f * VOXEL_SIZE);
                form.sizeZ = std::max(form.sizeZ, 4.0f * VOXEL_SIZE);
                break;

            case FormationType::CUBE:
                form.sizeX = std::max(form.sizeX, 3.0f * VOXEL_SIZE);
                form.sizeY = std::max(form.sizeY, 3.0f * VOXEL_SIZE);
                form.sizeZ = std::max(form.sizeZ, 3.0f * VOXEL_SIZE);
                break;

            case FormationType::CYLINDER:
                form.radius = std::max(form.radius, 1.5f * VOXEL_SIZE);
                form.sizeY = std::max(form.sizeY, 3.0f * VOXEL_SIZE);
                break;

            default:
                break;
        }
    }

    inline std::vector<FormationParams> spellFormations(
            const ResolvedSpellDefinition& spell) {
        const int count = std::clamp(spell.copies, 1, 5);
        FormationParams form = spell.formation;

        if (count > 1) {
            const float scale = 1.0f / static_cast<float>(count);
            form.radius *= scale;
            form.sizeX *= scale;
            form.sizeY *= scale;
            form.sizeZ *= scale;
            clampFormationSize(form);
        }

        std::vector<FormationParams> forms;
        forms.reserve(static_cast<std::size_t>(count));

        const float spacing = form.getBoundingRadius() * 2.0f;

        for (int i = 0; i < count; ++i) {
            form.center = spell.formation.center + spell.patternAxis *
                                                   ((static_cast<float>(i) - (count - 1) * 0.5f) * spacing);
            forms.push_back(form);
        }

        return forms;
    }

    inline void positionOrbitFormation(
            ResolvedSpellDefinition& spell,
            const glm::vec3& playerPosition,
            const glm::vec3& direction,
            const glm::vec3& upDirection) {
        if (!spell.orbitEnabled) return;

        spell.orbitUp = glm::dot(upDirection, upDirection) > 0.000001f
                        ? glm::normalize(upDirection)
                        : glm::vec3(0, 1, 0);

        spell.orbitAnchor = spell.orbitFollowsPlayer
                            ? playerPosition
                            : spell.formation.center;

        glm::vec3 radial = direction -
                           spell.orbitUp * glm::dot(direction, spell.orbitUp);

        if (glm::dot(radial, radial) < 0.000001f) {
            const glm::vec3 reference = std::abs(spell.orbitUp.y) < 0.9f
                                        ? glm::vec3(0, 1, 0)
                                        : glm::vec3(1, 0, 0);

            radial = glm::cross(spell.orbitUp, reference);
        }

        radial = glm::normalize(radial);

        const float radius =
                spellFormations(spell).front().getBoundingRadius();

        spell.formation.center =
                spell.orbitAnchor +
                radial * radius * (spell.orbitRange + 1.0f);
    }

    inline ResolvedSpellDefinition resolveSpellDefinition(
            const SpellDefinition& definition,
            const glm::vec3& center,
            const glm::vec3& direction,
            const glm::vec3& referenceUp = glm::vec3(0, 1, 0))
    {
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

        clampFormationSize(result.formation);

        result.copies = definition.pattern == SpellPattern::Multicast
                        ? std::clamp(definition.copies, 2, 5)
                        : 1;

        glm::vec3 up = referenceUp;

        if (glm::dot(up, up) < 0.000001f) {
            up = glm::vec3(0, 1, 0);
        }

        up = glm::normalize(up);

        if (std::abs(glm::dot(forward, up)) > 0.99f) {
            up = std::abs(forward.y) < 0.99f
                 ? glm::vec3(0, 1, 0)
                 : glm::vec3(0, 0, 1);
        }

        const glm::vec3 right = glm::normalize(glm::cross(forward, up));

        result.patternAxis = definition.alignment == SpellAlignment::Horizontal
                             ? right
                             : glm::normalize(glm::cross(right, forward));

        result.orbitEnabled = definition.motion == SpellMotion::Orbit;

        result.orbitFollowsPlayer =
                result.orbitEnabled &&
                definition.orbitCenter == OrbitCenter::Player;

        result.orbitRange = std::clamp(definition.orbitRange, 1.0f, 10.0f);

        result.physicsEnabled = definition.motion != SpellMotion::Static;

        result.launchSpeed = definition.motion == SpellMotion::Projectile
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