//
// All Rights Reserved by Lauro Schmeiser
//

#pragma once
#include <cstddef>
#include <cstdint>
#include <glm/glm.hpp>

namespace gl3 {
    struct TutorialSnapshot {
        glm::vec3 playerPos{0.0f};
        glm::vec3 velocity{0.0f};
        uint32_t castCount = 0;
        size_t aliveEnemies = 0;
        bool enemiesSpawned = false;
    };

    class Tutorial {
    public:
        enum class Stage : uint8_t { Move, Run, Jump, Fall, Rotate, Cast, Resources, Interactions, Enemies, Done };

        void start(const TutorialSnapshot& snapshot);
        void update(const TutorialSnapshot& snapshot);

        Stage stage() const { return stage_; }
        const char* title() const;
        const char* text() const;

    private:
        void enter(Stage next, const TutorialSnapshot& snapshot);

        Stage stage_ = Stage::Move;
        glm::vec3 lastPos{0.0f};
        float walkedDistance = 0.0f;
        uint32_t castsAtStageStart = 0;
    };
}