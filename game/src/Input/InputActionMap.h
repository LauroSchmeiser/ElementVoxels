//
// All Rights Reserved by Lauro Schmeiser
//

#pragma once

#include <string>
#include <vector>
#include <glm/glm.hpp>
#include "../../../extern/robin_hood.h"
#include "InputManager.h"

struct InputAction {
    std::string name;
    std::vector<int> keys;
    bool mouseButton = false;

    bool isPressed = false;
    bool wasJustPressed = false;
    bool wasJustReleased = false;
    bool isHeld = false;
    float holdTime = 0.0f;
    float value = 0.0f;

    void update(const InputManager& input, float deltaTime = 0.0f) {
        wasJustPressed = false;
        wasJustReleased = false;

        bool previousPressed = isPressed;
        isPressed = false;

        for (int key : keys) {
            if (mouseButton
                ? input.isMousePressed(key)
                : input.isKeyPressed(key)) {
                isPressed = true;

                if (mouseButton
                    ? input.isMouseJustPressed(key)
                    : input.isKeyJustPressed(key)) {
                    wasJustPressed = true;
                    isHeld = false;
                    holdTime = 0.0f;
                }

                value = 1.0f;
                break;
            }
        }

        if (isPressed) {
            if (!wasJustPressed) {
                isHeld = true;
                holdTime += deltaTime;
            }
        } else {
            isHeld = false;
            holdTime = 0.0f;

            if (previousPressed) {
                wasJustReleased = true;
            }
        }
    }

    bool isActivelyPressed() const { return isPressed; }
    bool isJustPressed() const { return wasJustPressed; }
    bool isJustReleased() const { return wasJustReleased; }
    bool isHolding() const { return isHeld; }
    float getHoldTime() const { return holdTime; }

    float getNormalizedHoldTime(float maxHoldTime) const {
        return glm::clamp(holdTime / maxHoldTime, 0.0f, 1.0f);
    }
};

class InputActionMap {
public:
    InputAction& addAction(
            const std::string& name,
            std::vector<int> keys
    ) {
        return actions[name] = {name, keys};
    }

    InputAction& addMouseAction(
            const std::string& name,
            int button
    ) {
        InputAction& action = actions[name] = {name, {button}};
        action.mouseButton = true;
        return action;
    }

    void update(const InputManager& input, float deltaTime = 0.0f) {
        for (auto& [name, action] : actions) {
            action.update(input, deltaTime);
        }
    }

    InputAction& operator[](const std::string& name) {
        return actions[name];
    }

    std::vector<InputAction*> getHeldActions() {
        std::vector<InputAction*> heldActions;

        for (auto& [name, action] : actions) {
            if (action.isHeld) {
                heldActions.push_back(&action);
            }
        }

        return heldActions;
    }

private:
    robin_hood::unordered_map<std::string, InputAction> actions;
};