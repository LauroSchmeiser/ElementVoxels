//
// Created by lauro on 24/12/2026.
//

#pragma once

#include <array>
#include <cstddef>

namespace gl3 {

    enum class SpellCastMode { Standard, Continuous, Focused };
    enum class SpellShape { Sphere, Wall, Platform, Cube, Cylinder };
    enum class SpellMotion { Static, Projectile, Orbit };
    enum class SpellPattern { Single, Multicast, Mirror, Sequence };
    enum class SpellState { Adaptive, Solid, Fluid, Dense, Viscous };
    enum class SpellTrigger { None, Timer, Bounces, Destruct };
    enum class SpellReaction { None, Explosion, Cast, Convert };

    struct SpellcraftPreset {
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

    using SpellcraftLoadout = std::array<SpellcraftPreset, 3>;

    struct SpellcraftPreview {
        float mass;
        float radius;
        float speed;
        float materialCost;
    };

    SpellcraftPreview previewSpellcraft(const SpellcraftPreset& preset);

    class SpellcraftUI {
    public:
        void draw(SpellcraftLoadout& loadout, float height);

    private:
        std::size_t selectedPreset = 0;
        int selectedCategory = -1;
        float zoom = 0.0f;
    };

}