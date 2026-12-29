#pragma once
#include <array>
#include <cstdint>

namespace gl3 {
    enum class SpellShape { Sphere, Wall, Platform, Cube, Cylinder, HollowSphere, Spear};
    enum class SpellMotion { Static, Projectile, Orbit };
    enum class SpellTrigger { None, Timer, Collisions, Material };
    enum class SpellReaction { None, DamageBurst, Explosion, Convert, Expand, Cast };

    // What a flying spell carries: when to fire, and what happens then.
    struct SpellPayload {
        SpellTrigger trigger = SpellTrigger::None;
        SpellReaction reaction = SpellReaction::None;
        float delay = 1.0f;
        int collisions = 1;
        std::uint32_t material = 0;    // for SpellTrigger::Material
        float radius = 0.0f;           // effect radius in world units

        // for SpellReaction::Cast (the child has no payload, so no chain reactions)
        SpellShape castShape = SpellShape::Sphere;
        SpellMotion castMotion = SpellMotion::Projectile;
        float castScale = 0.5f;
        std::array<bool, 10> materials{};
    };
}
