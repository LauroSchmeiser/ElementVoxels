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
            case Stage::Run: return "2. Running";
            case Stage::Jump: return "3. Jumping";
            case Stage::Fall: return "4. Gravity";
            case Stage::Rotate: return "5. Spacial Movement";
            case Stage::Cast: return "6. Casting";
            case Stage::Resources: return "7. Resources";
            case Stage::Interactions: return "8. Interactions";
            case Stage::Enemies: return "9. Enemy types";
            case Stage::Done: return "Tutorial complete";
        }
        return "";
    }

    const char* Tutorial::text() const {
        switch (stage_) {
            case Stage::Move:
                return "Walk around with W A S D. Walk a good distance to continue.";
            case Stage::Run:
                return "Running can increase your speed while on a surface, press SHIFT to Run! ";
            case Stage::Jump:
                return "Press Space to jump.";
            case Stage::Fall:
                return "In Space Gravity pulls you towards the nearest and largest Sun. Let yourself fall to continue. ";
            case Stage::Rotate:
                return "While in Space, Up is not always the same, Use the Q and E Keys to rotate your body. "
                       "Rotate yourself to you land on your feet to continue!";
            case Stage::Cast:
                return "Fire a spell from your loadout with the cast keys (CastSlot 1-3). "
                       "Casting a Spell takes nearby Resources of one material "
                       "and creates a structure or a projectile from them. "
                       "Spells are built in the spell editor. "
                       "There you can customize each to fit your playstyle."
                       "you can even select which materials a spell can use in the Matter Section!";
            case Stage::Resources:
                return "Casting a spell costs Resources, since Matter is transferred to a different point. "
                       "Resources do not refill, so be careful not to be too greedy, "
                       "wasting all nearby Resources nearby can bring you into dangerous situations."
                       "A Spells Cost depends on its Scale, as well as some other properties.";
            case Stage::Interactions:
                return "Not every Material is the same, each varies in their Hardness, as well as rarity. "
                       "Some Materials even have unique properties, using them creatively can unlock new ways to defeat your enemies! "
                       "But be weary, some materials might also be a danger to you as well!"
                       "To continue, use a projectile with the Fire Material to burn a hole in any other surface!";
            case Stage::Enemies:
                return "Each enemy type behaves differently and has its own weakness. "
                       "Defeat all of them to finish the tutorial.";
            case Stage::Done:
                return "You know the basics. Experiment in the sandbox or start a run.";
        }
        return "";
    }
}