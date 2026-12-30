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
    enum class TargetingType {
        PlayerPosition,
        FreeTargeting,
        EnemyPosition,
        SnapToSurface,
        FixedDistance
    };
    enum class SpellPattern { Single, Multicast, Radial, Mirror, Sequence};
    enum class RadialDirection { Outward, Inward };
    enum class SpellAlignment { Horizontal, Vertical };
    enum class SpellState { Adaptive, Solid, Fluid, Dense, Viscous };

    struct SpellDefinition {
        SpellCastMode castMode = SpellCastMode::Standard;
        SpellShape shape = SpellShape::Sphere;
        SpellMotion motion = SpellMotion::Projectile;
        TargetingType targeting = TargetingType::FreeTargeting;
        float targetDistance = 35.0f;
        float hollowThickness = 0.5f;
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
        float scale = 1.0f;
        int copies = 3;
        int radialCopies = 10;
        RadialDirection radialDirection = RadialDirection::Outward;
        bool mirror = false;
        bool sequence = false;
        int sequenceSteps = 3;
        float sequenceInterval = 0.25f;
        float delay = 1.0f;
        int bounces = 2;                  // collisions needed for SpellTrigger::Collisions
        int triggerMaterial = 0;
        SpellShape castShape = SpellShape::Sphere;
        SpellMotion castMotion = SpellMotion::Projectile;
        float castScale = 0.5f;
    };

    using SpellcraftLoadout = std::array<SpellDefinition, 3>;

    struct ResolvedSpellDefinition {
        FormationParams formation;
        int copies = 1;
        bool radial = false;
        bool radialInward = false;
        bool mirror = false;
        bool sequence = false;
        int sequenceSteps = 1;
        float sequenceInterval = 0.0f;
        glm::vec3 patternOrigin = glm::vec3(0.0f);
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
        uint64_t orbitEnemyBodyId = 0;
        glm::vec3 orbitAnchor = glm::vec3(0.0f);
        glm::vec3 orbitUp = glm::vec3(0, 1, 0);
    };

    // Spears stop growing at this scale. Anything above it becomes hardness and pierce depth.
    constexpr float kSpearMaxScale = 2.5f;

    inline float spearOverflow(float scale, float sizeMultiplier = 1.0f) {
        const float wanted = (1.0f + 2.0f * std::clamp(scale, 0.1f, 30.0f)) * sizeMultiplier;
        return std::max(1.0f, wanted / (1.0f + 2.0f * kSpearMaxScale));
    }

    // +2 hardness for every doubling of the excess
    inline float spearHardnessBonus(float overflow) {
        return 2.0f * std::log2(overflow);
    }

    // More copies means a smaller effect per copy
    inline float spellEffectRadius(const SpellDefinition& d, int copies) {
        float scale = std::clamp(d.scale, 0.1f, 30.0f);
        if (d.shape == SpellShape::Spear) scale = std::min(scale, kSpearMaxScale);
        const float radius = VOXEL_SIZE * (2.0f + 4.0f * scale) /
                             std::sqrt(static_cast<float>(std::max(1, copies)));
        return std::clamp(radius, 3.0f * VOXEL_SIZE, 20.0f * VOXEL_SIZE);
    }

    inline int spellVoxelLimit(float boundingRadius, float costScale) {
        const float voxelVolume = VOXEL_SIZE * VOXEL_SIZE * VOXEL_SIZE;
        const float base = std::pow(boundingRadius, 4.0f) / voxelVolume;
        // Above 500 the cost keeps rising with size, more gently, up to 4000
        constexpr float kKnee = 500.0f;
        const float kneeRadius = std::pow(kKnee * voxelVolume, 0.25f);
        const float grown = base <= kKnee ? base
                                          : kKnee * std::pow(boundingRadius / kneeRadius, 1.5f);
        const int limited = static_cast<int>(std::clamp(grown, 10.0f, 4000.0f));
        return std::max(
                4,
                static_cast<int>(limited * std::clamp(costScale, 0.05f, 1.0f)));
    }

    constexpr float kFluidCostFraction = 1.0f / 3.0f;

    // Cost of one cast. A capped spear still pays for its extra hardness and pierce.
    inline int spellVoxelCost(const FormationParams& form, float costScale) {
        const int base = spellVoxelLimit(form.getBoundingRadius(), costScale);
        const int cost = std::min(4000, static_cast<int>(base * std::sqrt(form.pierceMultiplier)));
        return form.fluid ? std::max(4, static_cast<int>(cost * kFluidCostFraction)) : cost;
    }

    constexpr int kMaxSpellVoxelCost = 1000000;

    // Voxels needed to fill every construct of a cast
    inline int spellVolumeCost(const std::vector<FormationParams>& forms, float costScale) {
        constexpr float pi = 3.14159265358979323846f;
        float total = 0.0f;
        for (const FormationParams& f : forms) {
            float volume = f.sizeX * f.sizeY * f.sizeZ;
            switch (f.type) {
                case FormationType::SPHERE:
                    volume = 4.0f / 3.0f * pi * f.radius * f.radius * f.radius;
                    break;
                case FormationType::HOLLOW_SPHERE:
                    volume = 4.0f / 3.0f * pi * f.radius * f.radius * f.radius *
                             (1.0f - f.innerRatio * f.innerRatio * f.innerRatio);
                    break;
                case FormationType::CYLINDER:
                    volume = pi * f.radius * f.radius * f.sizeY;
                    break;
                case FormationType::SPEAR:
                    volume = pi * 0.25f * f.sizeX * f.sizeX * f.sizeZ * 0.5f * f.pierceMultiplier;
                    break;
                default:
                    break;
            }
            total += f.fluid ? volume * kFluidCostFraction : volume;
        }
        const float voxels = total / (VOXEL_SIZE * VOXEL_SIZE * VOXEL_SIZE) *
                             std::clamp(costScale, 0.05f, 1.0f);
        return static_cast<int>(std::min(voxels, static_cast<float>(kMaxSpellVoxelCost)));
    }

    inline void clampFormationSize(FormationParams& form) {
        switch (form.type) {
            case FormationType::SPHERE:
                form.radius = std::max(form.radius, 1.5f * VOXEL_SIZE);
                break;

            case FormationType::HOLLOW_SPHERE:
                form.radius = std::max(form.radius, 3.0f * VOXEL_SIZE);
                form.innerRatio = std::min(form.innerRatio,
                                           std::max(0.0f, 1.0f - 1.5f * VOXEL_SIZE / form.radius));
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

            case FormationType::SPEAR: {
                // Thinner than this does not survive the voxel grid as a construct
                const float minimumWidth = 2.5f * VOXEL_SIZE;
                if (form.sizeX < minimumWidth) {
                    const float factor = minimumWidth / form.sizeX;
                    form.sizeX *= factor;
                    form.sizeY *= factor;
                    form.sizeZ *= factor;
                }
                break;
            }

            default:
                break;
        }
    }

    inline std::vector<glm::vec3> spellRadialDirections(int count) {
        std::vector<glm::vec3> dirs;
        dirs.reserve(static_cast<std::size_t>(count));
        const float goldenAngle = glm::pi<float>() * (3.0f - std::sqrt(5.0f));
        for (int i = 0; i < count; ++i) {
            const float y = 1.0f - (2.0f * static_cast<float>(i) + 1.0f) / static_cast<float>(count);
            const float r = std::sqrt(std::max(0.0f, 1.0f - y * y));
            const float theta = goldenAngle * static_cast<float>(i);
            dirs.push_back(glm::vec3(std::cos(theta) * r, y, std::sin(theta) * r));
        }
        return dirs;
    }

    inline std::vector<FormationParams> spellFormations(const ResolvedSpellDefinition& spell) {
        if (spell.radial) {
            const int count = std::clamp(spell.copies, 5, 25);
            const float shellRadius = spell.formation.getBoundingRadius();
            const float scale = 1.0f / std::sqrt(static_cast<float>(count));
            FormationParams copy = spell.formation;
            copy.radius *= scale;
            copy.sizeX *= scale;
            copy.sizeY *= scale;
            copy.sizeZ *= scale;
            clampFormationSize(copy);
            std::vector<FormationParams> forms;
            forms.reserve(static_cast<std::size_t>(count));
            for (const glm::vec3& dir : spellRadialDirections(count)) {
                FormationParams form = copy;
                form.center = spell.formation.center + dir * shellRadius;
                if (form.type == FormationType::SPEAR)
                    form.normal = spell.radialInward ? -dir : dir;
                forms.push_back(form);
            }
            return forms;
        }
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

        // Spears lie side by side, so their width sets the gap. Using the length
        // pushed the outer copies off screen.
        const float spacing = form.type == FormationType::SPEAR
                              ? form.sizeX * 1.5f
                              : form.getBoundingRadius() * 2.0f;

        for (int i = 0; i < count; ++i) {
            form.center = spell.formation.center + spell.patternAxis *
                                                   ((static_cast<float>(i) - (count - 1) * 0.5f) * spacing);
            forms.push_back(form);
        }

        return forms;
    }

    inline void positionOrbitFormation(
            ResolvedSpellDefinition& spell,
            const glm::vec3& direction,
            const glm::vec3& upDirection) {
        if (!spell.orbitEnabled) return;

        spell.orbitUp = glm::dot(upDirection, upDirection) > 0.000001f
                        ? glm::normalize(upDirection)
                        : glm::vec3(0, 1, 0);

        spell.orbitAnchor = spell.formation.center;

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

    struct SpellShot {
        FormationParams formation;
        glm::vec3 direction = glm::vec3(0, 0, -1);
        float delay = 0.0f;
    };

    inline std::vector<SpellShot> spellShots(const ResolvedSpellDefinition& spell, const glm::vec3& launchDir) {
        const auto forms = spellFormations(spell);
        const glm::vec3 forward = glm::dot(launchDir, launchDir) > 1e-6f
                                  ? glm::normalize(launchDir) : glm::vec3(0, 0, -1);

        std::vector<glm::vec3> dirs;
        if (spell.radial) {
            dirs = spellRadialDirections(static_cast<int>(forms.size()));
            for (glm::vec3& dir : dirs) {
                if (spell.radialInward) dir = -dir;
            }
        } else {
            dirs.assign(forms.size(), forward);
        }

        std::vector<SpellShot> shots;
        shots.reserve(forms.size() * 2);
        for (std::size_t i = 0; i < forms.size(); ++i) {
            shots.push_back({forms[i], dirs[i], 0.0f});
        }

        if (spell.mirror) {
            const std::size_t baseCount = shots.size();
            for (std::size_t i = 0; i < baseCount; ++i) {
                SpellShot mirrored = shots[i];
                mirrored.formation.center = 2.0f * spell.patternOrigin - mirrored.formation.center;
                mirrored.direction = -mirrored.direction;
                shots.push_back(mirrored);
            }
        }

        if (!spell.sequence) return shots;

        const int maxSteps = std::max(1, 60 / static_cast<int>(shots.size()));
        const int steps = std::clamp(spell.sequenceSteps, 2, std::max(2, maxSteps));
        const std::vector<SpellShot> layout = shots;
        shots.clear();
        shots.reserve(layout.size() * static_cast<std::size_t>(steps));
        for (int step = 0; step < steps; ++step) {
            for (SpellShot shot : layout) {
                shot.delay = static_cast<float>(step) * spell.sequenceInterval;
                shots.push_back(shot);
            }
        }
        return shots;
    }

    inline ResolvedSpellDefinition resolveSpellDefinition(
            const SpellDefinition& definition,
            const glm::vec3& center,
            const glm::vec3& direction,
            const glm::vec3& referenceUp = glm::vec3(0, 1, 0),
            float sizeMultiplier = 1.0f)   // environment bonus, used by the spear
    {
        ResolvedSpellDefinition result;

        const float radius = VOXEL_SIZE *
                             (1.0f + 2.0f * std::clamp(definition.scale, 0.1f, 30.0f));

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

            case SpellShape::Spear: {
                const float spearRadius = std::min(radius * sizeMultiplier,
                                                   VOXEL_SIZE * (1.0f + 2.0f * kSpearMaxScale));
                const float overflow = spearOverflow(definition.scale, sizeMultiplier);
                result.formation = FormationParams::Spear(
                        center, forward, spearRadius * 6.0f, spearRadius * 0.75f);
                result.formation.hardnessBonus = spearHardnessBonus(overflow);
                result.formation.pierceMultiplier = overflow;
                break;
            }

            case SpellShape::HollowSphere:
                result.formation = FormationParams::HollowSphere(
                        center, radius, 1.0f - std::clamp(definition.hollowThickness, 0.1f, 0.9f));
                break;
        }

        clampFormationSize(result.formation);

        result.formation.fluid = definition.state == SpellState::Fluid;
        result.copies = definition.pattern == SpellPattern::Multicast
                        ? std::clamp(definition.copies, 2, 5) : 1;
        result.mirror = definition.mirror;
        result.sequence = definition.sequence;
        result.sequenceSteps = definition.sequenceSteps;
        result.sequenceInterval = definition.sequenceInterval;
        result.radial = definition.pattern == SpellPattern::Radial;
        result.radialInward = definition.radialDirection == RadialDirection::Inward;
        if (result.radial) result.copies = std::clamp(definition.radialCopies, 5, 25);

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

        result.orbitEnabled = definition.motion == SpellMotion::Orbit && !result.radial;
        result.orbitRange = std::clamp(definition.orbitRange, 1.0f, 10.0f);
        result.physicsEnabled = definition.motion != SpellMotion::Static;
        const bool launches = definition.motion == SpellMotion::Projectile ||
                              (result.radial && definition.motion == SpellMotion::Orbit);
        result.launchSpeed = launches ? result.strength * 120.0f * VOXEL_SIZE : 0.0f;

        // Static constructs carry it on a SpellAnchor
        if (definition.trigger != SpellTrigger::None &&
            definition.reaction != SpellReaction::None) {
            auto payload = std::make_shared<SpellPayload>();
            payload->trigger = definition.trigger;
            payload->reaction = definition.reaction;
            payload->delay = definition.delay;
            payload->collisions = std::max(1, definition.bounces);
            payload->material = static_cast<std::uint32_t>(definition.triggerMaterial);
            payload->radius = spellEffectRadius(definition, result.copies);
            payload->castShape = definition.castShape;
            payload->castMotion = definition.castMotion;
            payload->castScale = definition.castScale;
            payload->materials = definition.materials;
            result.formation.payload = payload;
        }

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