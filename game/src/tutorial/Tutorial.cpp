//
// All Rights Reserved by Lauro Schmeiser
//

#include "Tutorial.h"

namespace gl3 {
    namespace {
        constexpr float kWalkDistance = 40.0f;
        constexpr float kVerticalSpeed = 3.0f;
    }

    void Tutorial::start(const TutorialSnapshot& snapshot) {
        walkedDistance = 0.0f;
        lastPos = snapshot.playerPos;
        enter(Stage::Move, snapshot);
    }

    void Tutorial::enter(Stage next, const TutorialSnapshot& snapshot) {
        stage_ = next;
        castsAtStageStart = snapshot.castCount;
    }

    void Tutorial::update(const TutorialSnapshot& snapshot) {
        switch (stage_) {
            case Stage::Move: {
                const glm::vec3 delta = snapshot.playerPos - lastPos;
                walkedDistance += glm::length(glm::vec2(delta.x, delta.z));
                lastPos = snapshot.playerPos;
                if (walkedDistance >= kWalkDistance) {
                    enter(Stage::Jump, snapshot);
                }
                break;
            }
            case Stage::Jump:
                if (snapshot.velocity.y > kVerticalSpeed) {
                    enter(Stage::Fall, snapshot);
                }
                break;
            case Stage::Fall:
                if (snapshot.velocity.y < -kVerticalSpeed) {
                    enter(Stage::Cast, snapshot);
                }
                break;
            case Stage::Cast:
                if (snapshot.castCount > castsAtStageStart) {
                    enter(Stage::Enemies, snapshot);
                }
                break;
            case Stage::Enemies:
                if (snapshot.enemiesSpawned && snapshot.aliveEnemies == 0) {
                    enter(Stage::Done, snapshot);
                }
                break;
            case Stage::Done:
                break;
        }
    }

    const char* Tutorial::title() const {
        switch (stage_) {
            case Stage::Move: return "1. Movement";
            case Stage::Jump: return "2. Jumping";
            case Stage::Fall: return "3. Gravity";
            case Stage::Cast: return "4. Casting";
            case Stage::Enemies: return "5. Enemy types";
            case Stage::Done: return "Tutorial complete";
        }
        return "";
    }

    const char* Tutorial::text() const {
        switch (stage_) {
            case Stage::Move:
                return "Walk around with W A S D. Walk a good distance to continue.";
            case Stage::Jump:
                return "Press Space to jump.";
            case Stage::Fall:
                return "Gravity pulls everything back down. Let yourself fall to continue.";
            case Stage::Cast:
                return "Fire a spell from your loadout with the cast keys (CastSlot 1-3). "
                       "Spells are built in the spell editor.";
            case Stage::Enemies:
                return "Each enemy type behaves differently and has its own weakness. "
                       "Defeat all of them to finish the tutorial.";
            case Stage::Done:
                return "You know the basics. Experiment in the sandbox or start a run.";
        }
        return "";
    }
}