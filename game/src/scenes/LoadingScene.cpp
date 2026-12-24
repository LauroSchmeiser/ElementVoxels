#include "LoadingScene.h"
#include "../Game.h"
#include "../SceneId.h"

#include <algorithm>

#include <imgui.h>
#include <GLFW/glfw3.h>
#include <chrono>
#include <iostream>

namespace gl3 {

    void LoadingScene::onEnter(Game& game) {
        progress = 0.0f;
        displayedProgress = 0.0f;
        game.beginGameplayPreload(true);
        glfwSetInputMode(game.getWindow(), GLFW_CURSOR, GLFW_CURSOR_NORMAL);
    }

    void LoadingScene::onExit(Game&) {
    }

    void LoadingScene::update(Game& game, float) {
        const auto start = std::chrono::steady_clock::now();

        progress = game.tickGameplayPreload();

        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - start
        );

        if (elapsed.count() > 8) {
            std::cout << "Loading stage: "
                      << game.getGameplayPreloadStageName()
                      << " took " << elapsed.count() << " ms\n";
        }

        if (glfwGetInputMode(game.getWindow(), GLFW_CURSOR) != GLFW_CURSOR_NORMAL) {
            glfwSetInputMode(game.getWindow(), GLFW_CURSOR, GLFW_CURSOR_NORMAL);
        }
    }

    void LoadingScene::render(Game& game) {
        glViewport(0, 0, game.getWindowWidth(), game.getWindowHeight());
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        glEnable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);
        glDepthFunc(GL_LEQUAL);
        game.renderSkybox();
        glDepthMask(GL_TRUE);
        glDepthFunc(GL_LESS);

        game.imguiLayer.beginFrame();

        const float blend = std::min(1.0f, ImGui::GetIO().DeltaTime * 4.0f);
        displayedProgress += (progress - displayedProgress) * blend;

        const ImVec2 display = ImGui::GetIO().DisplaySize;
        const float margin = std::min(24.0f, display.x * 0.02f);

        ImGui::SetNextWindowPos(ImVec2(margin, margin), ImGuiCond_Always);
        ImGui::SetNextWindowSize(
                ImVec2(display.x - margin * 2.0f, display.y - margin * 2.0f),
                ImGuiCond_Always
        );

        ImGui::SetNextWindowBgAlpha(0.94f);

        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 16.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(20.0f, 16.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 5.0f);

        ImGui::PushStyleColor(
                ImGuiCol_WindowBg, ImVec4(0.035f, 0.055f, 0.085f, 1.0f)
        );
        ImGui::PushStyleColor(
                ImGuiCol_ChildBg, ImVec4(0.035f, 0.055f, 0.085f, 0.0f)
        );
        ImGui::PushStyleColor(
                ImGuiCol_Button, ImVec4(0.17f, 0.33f, 0.39f, 1.0f)
        );
        ImGui::PushStyleColor(
                ImGuiCol_ButtonHovered, ImVec4(0.22f, 0.46f, 0.49f, 1.0f)
        );
        ImGui::PushStyleColor(
                ImGuiCol_Header, ImVec4(0.17f, 0.33f, 0.39f, 0.85f)
        );
        ImGui::PushStyleColor(
                ImGuiCol_HeaderHovered, ImVec4(0.22f, 0.46f, 0.49f, 0.85f)
        );

        const ImGuiWindowFlags flags =
                ImGuiWindowFlags_NoDecoration |
                ImGuiWindowFlags_NoMove |
                ImGuiWindowFlags_NoSavedSettings;

        if (ImGui::Begin("Spellcraft Setup", nullptr, flags)) {
            ImGui::SetWindowFontScale(1.35f);
            ImGui::TextColored(
                    ImVec4(0.57f, 0.86f, 0.83f, 1.0f),
                    "SPELLCRAFT  /  PREPARE"
            );

            ImGui::TextWrapped(
                    "Set up your three spells, then press Ready to enter the world."
            );

            ImGui::TextDisabled(
                    "Visual prototype: choices and stats do not affect gameplay yet."
            );

            ImGui::Separator();

            const float footerHeight = 65.0f;

            spellcraftUI.draw(
                    game.getSpellcraftLoadout(),
                    std::max(
                            260.0f,
                            ImGui::GetContentRegionAvail().y - footerHeight
                    )
            );

            ImGui::Separator();

            const bool ready = progress >= 1.0f;

            ImGui::TextDisabled(
                    "%s", game.getGameplayPreloadStageName().c_str()
            );

            const float buttonWidth = 140.0f;
            const float barWidth = std::max(
                    1.0f,
                    ImGui::GetContentRegionAvail().x -
                    buttonWidth -
                    ImGui::GetStyle().ItemSpacing.x
            );

            ImGui::ProgressBar(
                    std::max(0.0f, std::min(displayedProgress, 1.0f)),
                    ImVec2(barWidth, 24.0f)
            );

            ImGui::SameLine();
            ImGui::BeginDisabled(!ready);

            if (ImGui::Button("READY", ImVec2(buttonWidth, 24.0f))) {
                game.requestSceneChange(SceneId::Gameplay);
            }

            ImGui::EndDisabled();
        }

        ImGui::End();
        ImGui::PopStyleColor(6);
        ImGui::PopStyleVar(3);

        game.imguiLayer.endFrame();
    }

}