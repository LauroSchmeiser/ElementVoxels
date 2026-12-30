#pragma once
#include <array>
#include <fstream>
#include <string>
#include <GLFW/glfw3.h>

namespace gl3 {

    // Rebindable gameplay keys. A code below 32 is a mouse button, -1 is unbound.
    class KeyBindings {
    public:
        struct State {
            bool isPressed = false, isHeld = false, wasJustPressed = false, wasJustReleased = false;
            bool isHolding() const { return isPressed; }
        };
        struct Binding {
            const char* id;
            const char* label;
            int primary, alternate;
        };
        static constexpr int kCount = 17;

        KeyBindings() { reset(); }

        void reset() {
            bindings_ = {{
                {"MoveForward", "Move forward", GLFW_KEY_W, GLFW_KEY_UP},
                {"MoveBack", "Move back", GLFW_KEY_S, GLFW_KEY_DOWN},
                {"MoveLeft", "Move left", GLFW_KEY_A, GLFW_KEY_LEFT},
                {"MoveRight", "Move right", GLFW_KEY_D, GLFW_KEY_RIGHT},
                {"Jump", "Jump", GLFW_KEY_SPACE, -1},
                {"Sprint", "Sprint", GLFW_KEY_LEFT_SHIFT, -1},
                {"Crouch", "Crouch", GLFW_KEY_LEFT_CONTROL, -1},
                {"RollLeft", "Roll left", GLFW_KEY_Q, -1},
                {"RollRight", "Roll right", GLFW_KEY_E, -1},
                {"CastSlot1", "Spell 1", GLFW_MOUSE_BUTTON_RIGHT, -1},
                {"CastSlot2", "Spell 2", GLFW_KEY_R, -1},
                {"CastSlot3", "Spell 3", GLFW_KEY_F, -1},
                {"Teleport", "Teleport", GLFW_KEY_1, -1},
                {"ConvertToFluid", "Convert to fluid", GLFW_KEY_2, -1},
                {"ExpandFluid", "Expand fluid", GLFW_KEY_3, -1},
                {"Pull", "Pull", GLFW_KEY_4, -1},
                {"AirReset", "Air slam", GLFW_KEY_C, -1},
            }};
        }

        // Once per frame
        void update(GLFWwindow* window) {
            if (!loaded_) { load(); loaded_ = true; }
            swallowedEscape_ = false;

            if (capturing_ >= 0 || waitForRelease_) {
                states_ = {};
                if (waitForRelease_) {   // the click or key that started/ended capture must not act
                    waitForRelease_ = firstDown(window) >= 0;
                    return;
                }
                const int code = firstDown(window);
                if (code < 0) return;
                if (code == GLFW_KEY_ESCAPE) swallowedEscape_ = true;
                else assign(capturing_, code);
                capturing_ = -1;
                waitForRelease_ = true;
                return;
            }

            for (int i = 0; i < kCount; ++i) {
                const bool down = isDown(window, bindings_[i].primary) ||
                                  isDown(window, bindings_[i].alternate);
                State& s = states_[i];
                s.wasJustPressed = down && !s.isPressed;
                s.wasJustReleased = !down && s.isPressed;
                s.isPressed = s.isHeld = down;
            }
        }

        const State& operator[](const std::string& id) const {
            for (int i = 0; i < kCount; ++i) {
                if (id == bindings_[i].id) return states_[i];
            }
            static const State none;
            return none;
        }

        std::string keyName(const std::string& id) const {
            for (const Binding& b : bindings_) {
                if (id == b.id) return name(b.primary);
            }
            return "-";
        }

        static std::string name(int code) {
            switch (code) {
                case -1: return "-";
                case GLFW_MOUSE_BUTTON_LEFT: return "LMB";
                case GLFW_MOUSE_BUTTON_RIGHT: return "RMB";
                case GLFW_MOUSE_BUTTON_MIDDLE: return "MMB";
                case GLFW_KEY_SPACE: return "Space";
                case GLFW_KEY_LEFT_SHIFT: return "L-Shift";
                case GLFW_KEY_RIGHT_SHIFT: return "R-Shift";
                case GLFW_KEY_LEFT_CONTROL: return "L-Ctrl";
                case GLFW_KEY_RIGHT_CONTROL: return "R-Ctrl";
                case GLFW_KEY_LEFT_ALT: return "L-Alt";
                case GLFW_KEY_TAB: return "Tab";
                case GLFW_KEY_ENTER: return "Enter";
                case GLFW_KEY_UP: return "Up";
                case GLFW_KEY_DOWN: return "Down";
                case GLFW_KEY_LEFT: return "Left";
                case GLFW_KEY_RIGHT: return "Right";
                default: break;
            }
            if (code < 32) return "Mouse " + std::to_string(code + 1);
            if (const char* n = glfwGetKeyName(code, 0)) {   // follows the keyboard layout
                std::string s = n;
                if (s.size() == 1 && s[0] >= 'a' && s[0] <= 'z') s[0] = static_cast<char>(s[0] - 32);
                return s;
            }
            return "Key " + std::to_string(code);
        }

        const std::array<Binding, kCount>& bindings() const { return bindings_; }
        int capturing() const { return capturing_; }
        bool swallowedEscape() const { return swallowedEscape_; }
        void startCapture(int index) { capturing_ = index; waitForRelease_ = true; }
        void cancelCapture() { capturing_ = -1; }
        void resetAndSave() { reset(); save(); }

    private:
        static constexpr const char* kFile = "keybindings.cfg";
        std::array<Binding, kCount> bindings_{};
        std::array<State, kCount> states_{};
        int capturing_ = -1;
        bool waitForRelease_ = false, swallowedEscape_ = false, loaded_ = false;

        static bool isDown(GLFWwindow* window, int code) {
            if (code < 0) return false;
            if (code < 32) return glfwGetMouseButton(window, code) == GLFW_PRESS;
            return glfwGetKey(window, code) == GLFW_PRESS;
        }

        static int firstDown(GLFWwindow* window) {
            for (int b = 0; b <= GLFW_MOUSE_BUTTON_LAST; ++b) if (isDown(window, b)) return b;
            for (int k = 32; k <= GLFW_KEY_LAST; ++k) if (isDown(window, k)) return k;
            return -1;
        }

        // A key already in use swaps places, so no two actions share one
        void assign(int index, int code) {
            const int previous = bindings_[index].primary;
            for (int i = 0; i < kCount; ++i) {
                if (i == index) continue;
                if (bindings_[i].primary == code) bindings_[i].primary = previous;
                if (bindings_[i].alternate == code) bindings_[i].alternate = -1;
            }
            bindings_[index].primary = code;
            bindings_[index].alternate = -1;
            save();
        }

        void save() const {
            std::ofstream out(kFile);
            for (const Binding& b : bindings_) out << b.id << ' ' << b.primary << ' ' << b.alternate << '\n';
        }

        void load() {
            std::ifstream in(kFile);
            std::string id;
            int primary, alternate;
            while (in >> id >> primary >> alternate) {
                if (primary < -1 || primary > GLFW_KEY_LAST || alternate < -1 || alternate > GLFW_KEY_LAST) continue;
                for (Binding& b : bindings_) {
                    if (id == b.id) { b.primary = primary; b.alternate = alternate; }
                }
            }
        }
    };
}
