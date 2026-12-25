//
// All Rights Reserved by Lauro Schmeiser
//

#pragma once

#include "../spells/SpellDefinition.h"
#include <cstddef>

namespace gl3 {
    class SpellcraftUI {
    public:
        void draw(SpellcraftLoadout& loadout, float height);

    private:
        std::size_t selectedPreset = 0;
        int selectedCategory = -1;
        float zoom = 0.0f;
    };
}