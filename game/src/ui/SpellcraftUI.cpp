//
// Created by lauro on 24/12/2026.
//

#include "SpellcraftUI.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include <imgui.h>

namespace gl3 {
    namespace {
        constexpr float pi = 3.14159265359f;

        constexpr const char* categoryNames[] = {
                "Matter", "Shape", "Motion", "Pattern", "State", "Reaction"
        };

        constexpr const char* categoryDescriptions[] = {
                "Choose how to cast, balance mass and radius, and filter source materials.",
                "Choose the form your gathered material takes.",
                "Choose whether the spell stays in place or moves.",
                "Repeat or arrange the cast into a larger pattern.",
                "Choose the physical state or character of the material.",
                "Choose when the spell reacts and what happens next."
        };

        constexpr const char* letters[] = { "M", "S", "M", "P", "S", "R" };

        const ImVec4 colors[] = {
                ImVec4(0.94f, 0.62f, 0.34f, 1.0f),
                ImVec4(0.40f, 0.75f, 0.95f, 1.0f),
                ImVec4(0.54f, 0.88f, 0.75f, 1.0f),
                ImVec4(0.87f, 0.66f, 0.95f, 1.0f),
                ImVec4(0.97f, 0.78f, 0.43f, 1.0f),
                ImVec4(0.97f, 0.48f, 0.57f, 1.0f)
        };

        float clamp01(float value) {
            return std::max(0.0f, std::min(value, 1.0f));
        }

        template<typename Enum, std::size_t N>
        void choices(const char* label, Enum& selected, const char* const (&names)[N]) {
            int current = static_cast<int>(selected);

            if (ImGui::Combo(label, &current, names, static_cast<int>(N))) {
                selected = static_cast<Enum>(current);
            }
        }

        void emblem(
                ImDrawList* draw,
                ImVec2 center,
                float radius,
                int category,
                bool active
        ) {
            const ImVec4 color = colors[category];
            const ImU32 outline = ImGui::ColorConvertFloat4ToU32(color);

            draw->AddCircleFilled(center, radius, IM_COL32(16, 23, 36, 245), 48);
            draw->AddCircle(center, radius, outline, 48, active ? 2.5f : 1.5f);
            draw->AddCircle(
                    center,
                    radius * 0.78f,
                    ImGui::ColorConvertFloat4ToU32(
                            ImVec4(color.x, color.y, color.z, 0.32f)
                    ),
                    48,
                    1.0f
            );

            ImFont* font = ImGui::GetFont();
            const float size = radius * 0.95f;
            const ImVec2 textSize = font->CalcTextSizeA(
                    size, 100.0f, 0.0f, letters[category]
            );

            draw->AddText(
                    font,
                    size,
                    ImVec2(
                            center.x - textSize.x * 0.5f,
                            center.y - textSize.y * 0.5f
                    ),
                    outline,
                    letters[category]
            );
        }

        void drawEditor(SpellcraftPreset& p, int category) {
            static const char* castModes[] = {
                    "Standard", "Continuous", "Focused"
            };

            static const char* shapes[] = {
                    "Sphere", "Wall", "Platform", "Cube", "Cylinder"
            };

            static const char* motions[] = {
                    "Static", "Projectile", "Orbit"
            };

            static const char* patterns[] = {
                    "Single", "Multicast", "Mirror", "Sequence"
            };

            static const char* states[] = {
                    "Adaptive", "Solid", "Fluid", "Dense", "Viscous"
            };

            static const char* triggers[] = {
                    "None", "Timer", "Bounces", "Destruct"
            };

            static const char* reactions[] = {
                    "None", "Explosion", "Cast", "Convert"
            };

            static const char* materials[] = {
                    "Stone", "Earth", "Sand", "Rock", "Metal",
                    "Ice / Water", "Crystal", "Flesh / Blood", "Eye", "Lava"
            };

            ImGui::PushItemWidth(-1.0f);

            switch (category) {
                case 0:
                    ImGui::TextUnformatted("CAST MODE");
                    choices("##cast", p.castMode, castModes);

                    ImGui::TextUnformatted("MASS  /  RADIUS");
                    ImGui::SliderFloat(
                            "##balance", &p.massBias, -1.0f, 1.0f, "%.2f"
                    );
                    ImGui::TextDisabled(
                            "More radius                         More mass"
                    );

                    ImGui::TextUnformatted("SCALE");
                    ImGui::SliderFloat(
                            "##scale", &p.scale, 0.0f, 1.0f, "%.2f"
                    );

                    ImGui::Spacing();
                    ImGui::TextUnformatted("SOURCE MATERIALS");
                    ImGui::TextDisabled(
                            "Included materials can be gathered for this spell."
                    );

                    for (std::size_t i = 0; i < p.materials.size(); ++i) {
                        ImGui::PushID(static_cast<int>(i));
                        ImGui::Checkbox(materials[i], &p.materials[i]);
                        ImGui::PopID();
                    }
                    break;

                case 1:
                    ImGui::TextUnformatted("FORM");
                    choices("##shape", p.shape, shapes);
                    break;

                case 2:
                    ImGui::TextUnformatted("MOVEMENT");
                    choices("##motion", p.motion, motions);
                    break;

                case 3:
                    ImGui::TextUnformatted("CAST PATTERN");
                    choices("##pattern", p.pattern, patterns);

                    if (p.pattern == SpellPattern::Multicast ||
                        p.pattern == SpellPattern::Sequence) {
                        ImGui::TextUnformatted("COPIES");
                        ImGui::SliderInt("##copies", &p.copies, 2, 8);
                    }
                    break;

                case 4:
                    ImGui::TextUnformatted("MATERIAL STATE");
                    choices("##state", p.state, states);
                    break;

                case 5:
                    ImGui::TextUnformatted("TRIGGER");
                    choices("##trigger", p.trigger, triggers);

                    if (p.trigger == SpellTrigger::Timer) {
                        ImGui::TextUnformatted("DELAY");
                        ImGui::SliderFloat(
                                "##delay", &p.delay, 0.1f, 10.0f, "%.1f s"
                        );
                    } else if (p.trigger == SpellTrigger::Bounces) {
                        ImGui::TextUnformatted("BOUNCES");
                        ImGui::SliderInt("##bounces", &p.bounces, 1, 10);
                    }

                    ImGui::TextUnformatted("EFFECT");
                    choices("##reaction", p.reaction, reactions);
                    break;
            }

            ImGui::PopItemWidth();
        }

        void stat(const char* label, float value, float width, ImU32 color) {
            ImGui::BeginGroup();

            ImGui::TextDisabled("%s", label);
            ImGui::PushStyleColor(ImGuiCol_PlotHistogram, color);

            char text[8];
            std::snprintf(
                    text,
                    sizeof(text),
                    "%d",
                    static_cast<int>(value * 100.0f + 0.5f)
            );

            ImGui::ProgressBar(value, ImVec2(width, 32.0f), text);

            ImGui::PopStyleColor();
            ImGui::EndGroup();
        }
    }

    SpellcraftPreview previewSpellcraft(const SpellcraftPreset& p) {
        const float mass =
                0.48f + 0.22f * p.massBias + 0.18f * (p.scale - 0.5f);

        const float radius =
                0.48f - 0.22f * p.massBias + 0.24f * (p.scale - 0.5f);

        float speed = p.motion == SpellMotion::Static
                      ? 0.0f
                      : (p.motion == SpellMotion::Orbit ? 0.35f : 0.65f);

        if (p.motion != SpellMotion::Static) {
            if (p.castMode == SpellCastMode::Focused) speed += 0.10f;
            if (p.state == SpellState::Dense) speed -= 0.08f;
        }

        const int copies = p.pattern == SpellPattern::Single
                           ? 1
                           : (p.pattern == SpellPattern::Mirror ? 2 : p.copies);

        const float cost =
                (0.12f + mass * 0.30f + radius * 0.18f) *
                (1.0f + 0.18f * static_cast<float>(copies - 1));

        return {
                clamp01(mass),
                clamp01(radius),
                clamp01(speed),
                clamp01(cost)
        };
    }

    void SpellcraftUI::draw(SpellcraftLoadout& loadout, float height) {
        selectedPreset = std::min(selectedPreset, loadout.size() - 1);

        ImGui::BeginChild(
                "SpellcraftEditor",
                ImVec2(0.0f, height),
                false,
                ImGuiWindowFlags_NoScrollbar
        );

        ImGui::SetWindowFontScale(1.35f);
        ImGui::TextDisabled("YOUR SPELLBOOK");

        for (std::size_t i = 0; i < loadout.size(); ++i) {
            if (i != 0) ImGui::SameLine();

            char label[32];
            std::snprintf(label, sizeof(label), "SPELL %zu", i + 1);

            if (ImGui::Selectable(
                    label,
                    selectedPreset == i,
                    0,
                    ImVec2(100.0f, 26.0f)
            )) {
                if (selectedPreset != i) {
                    selectedPreset = i;
                    selectedCategory = -1;
                    zoom = 0.0f;
                }
            }
        }

        SpellcraftPreset& current = loadout[selectedPreset];

        const float statsHeight = 100.0f;
        const float bookHeight = std::max(
                160.0f,
                ImGui::GetContentRegionAvail().y - statsHeight
        );

        ImGui::BeginChild(
                "SpellcraftBook",
                ImVec2(0.0f, bookHeight),
                false,
                ImGuiWindowFlags_NoScrollbar
        );

        ImGui::SetWindowFontScale(1.35f);

        const ImVec2 bookMin = ImGui::GetWindowPos();
        const ImVec2 bookSize = ImGui::GetWindowSize();
        const ImVec2 bookMax(
                bookMin.x + bookSize.x,
                bookMin.y + bookSize.y
        );

        const float spineX = bookMin.x + bookSize.x * 0.5f;
        ImDrawList* bookDraw = ImGui::GetWindowDrawList();

        bookDraw->AddRectFilled(
                bookMin,
                bookMax,
                IM_COL32(43, 35, 38, 255),
                10.0f
        );

        bookDraw->AddRectFilled(
                ImVec2(bookMin.x + 5.0f, bookMin.y + 5.0f),
                ImVec2(spineX - 2.0f, bookMax.y - 5.0f),
                IM_COL32(72, 59, 53, 255),
                6.0f
        );

        bookDraw->AddRectFilled(
                ImVec2(spineX + 2.0f, bookMin.y + 5.0f),
                ImVec2(bookMax.x - 5.0f, bookMax.y - 5.0f),
                IM_COL32(78, 64, 56, 255),
                6.0f
        );

        bookDraw->AddLine(
                ImVec2(spineX, bookMin.y + 10.0f),
                ImVec2(spineX, bookMax.y - 10.0f),
                IM_COL32(23, 19, 22, 200),
                3.0f
        );

        bookDraw->AddRect(
                ImVec2(bookMin.x + 5.0f, bookMin.y + 5.0f),
                ImVec2(bookMax.x - 5.0f, bookMax.y - 5.0f),
                IM_COL32(178, 146, 104, 170),
                6.0f,
                0,
                1.5f
        );

        zoom = std::min(1.0f, zoom + ImGui::GetIO().DeltaTime * 5.0f);

        const float footerHeight = ImGui::GetFrameHeightWithSpacing();
        const float pageHeight = std::max(
                80.0f,
                ImGui::GetContentRegionAvail().y - footerHeight
        );

        const float spacing = ImGui::GetStyle().ItemSpacing.x;
        const float pageWidth = std::max(
                1.0f,
                (ImGui::GetContentRegionAvail().x - spacing) * 0.5f
        );

        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0, 0, 0, 0));

        ImGui::BeginChild(
                "SpellcraftSlots",
                ImVec2(pageWidth, pageHeight),
                false,
                ImGuiWindowFlags_NoScrollbar
        );

        ImGui::SetWindowFontScale(1.35f);
        ImGui::TextUnformatted("DISCIPLINES");

        const ImVec2 available = ImGui::GetContentRegionAvail();
        const float orbit = std::max(
                20.0f,
                std::min(available.x * 0.29f, available.y * 0.30f)
        );

        const float nodeRadius = std::max(
                14.0f,
                std::min(30.0f, orbit * 0.35f)
        );

        const ImVec2 origin = ImGui::GetCursorScreenPos();
        const ImVec2 center(
                origin.x + available.x * 0.5f,
                origin.y + available.y * 0.48f
        );

        ImDrawList* slotsDraw = ImGui::GetWindowDrawList();

        slotsDraw->AddCircle(
                center,
                orbit,
                IM_COL32(204, 181, 149, 100),
                64,
                1.0f
        );

        slotsDraw->AddCircleFilled(
                center,
                nodeRadius * 0.40f,
                IM_COL32(225, 203, 171, 120),
                32
        );

        for (int i = 0; i < 6; ++i) {
            const float angle =
                    -pi * 0.5f + static_cast<float>(i) * pi / 3.0f;

            const ImVec2 node(
                    center.x + std::cos(angle) * orbit,
                    center.y + std::sin(angle) * orbit
            );

            ImGui::SetCursorScreenPos(
                    ImVec2(node.x - nodeRadius, node.y - nodeRadius)
            );

            ImGui::PushID(i);

            const bool clicked = ImGui::InvisibleButton(
                    "category",
                    ImVec2(nodeRadius * 2.0f, nodeRadius * 2.0f)
            );

            const bool hovered = ImGui::IsItemHovered();

            emblem(
                    slotsDraw,
                    node,
                    nodeRadius,
                    i,
                    hovered || selectedCategory == i
            );

            if (hovered) {
                ImGui::SetTooltip("%s", categoryNames[i]);
            }

            if (clicked && selectedCategory != i) {
                selectedCategory = i;
                zoom = 0.0f;
            }

            ImGui::PopID();

            const ImVec2 textSize = ImGui::CalcTextSize(categoryNames[i]);

            slotsDraw->AddText(
                    ImVec2(
                            node.x - textSize.x * 0.5f,
                            node.y + nodeRadius + 3.0f
                    ),
                    IM_COL32(238, 224, 202, 255),
                    categoryNames[i]
            );
        }

        ImGui::EndChild();
        ImGui::SameLine();

        ImGui::BeginChild(
                "SpellcraftDetails",
                ImVec2(0.0f, pageHeight),
                false
        );

        ImGui::SetWindowFontScale(1.35f);

        if (selectedCategory < 0) {
            ImGui::TextUnformatted("SPELL DETAILS");
            ImGui::Separator();
            ImGui::TextWrapped(
                    "Select a discipline on the left page to configure this spell."
            );
        } else {
            const int category = selectedCategory;

            ImGui::TextColored(
                    colors[category],
                    "%s",
                    categoryNames[category]
            );

            ImGui::TextWrapped("%s", categoryDescriptions[category]);
            ImGui::Separator();
            ImGui::Spacing();

            drawEditor(current, category);
        }

        ImGui::EndChild();
        ImGui::PopStyleColor();

        const float buttonWidth = 100.0f;
        const float buttonsWidth = buttonWidth * 2.0f + spacing;

        ImGui::SetCursorPosX(
                std::max(
                        ImGui::GetCursorPosX(),
                        ImGui::GetWindowContentRegionMax().x - buttonsWidth
                )
        );

        ImGui::BeginDisabled(selectedCategory <= 0);

        if (ImGui::Button("< Previous", ImVec2(buttonWidth, 0.0f))) {
            --selectedCategory;
            zoom = 0.0f;
        }

        ImGui::EndDisabled();
        ImGui::SameLine();

        ImGui::BeginDisabled(selectedCategory >= 5);

        if (ImGui::Button("Next >", ImVec2(buttonWidth, 0.0f))) {
            ++selectedCategory;
            zoom = 0.0f;
        }

        ImGui::EndDisabled();

        ImGui::EndChild();

        const SpellcraftPreview preview = previewSpellcraft(current);

        ImGui::Separator();
        ImGui::TextDisabled("SPELL PROFILE  /  CONCEPT PREVIEW");

        const float statWidth = std::max(
                1.0f,
                (ImGui::GetContentRegionAvail().x - spacing * 3.0f) / 4.0f
        );

        stat("MASS", preview.mass, statWidth, IM_COL32(235, 159, 87, 255));
        ImGui::SameLine();
        stat("RADIUS", preview.radius, statWidth, IM_COL32(102, 190, 242, 255));
        ImGui::SameLine();
        stat("SPEED", preview.speed, statWidth, IM_COL32(128, 224, 190, 255));
        ImGui::SameLine();
        stat("COST", preview.materialCost, statWidth, IM_COL32(242, 140, 150, 255));

        ImGui::EndChild();
    }
}