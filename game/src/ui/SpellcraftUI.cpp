//
// All Rights Reserved by Lauro Schmeiser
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

        void drawFormationPreview(
                const SpellDefinition& definition,
                ImDrawList* draw,
                const ImVec2& center,
                float radius
        ) {
            const auto resolved = resolveSpellDefinition(
                    definition,
                    glm::vec3(0.0f),
                    glm::vec3(0.0f, 0.0f, -1.0f)
            );

            const auto forms = spellFormations(resolved);

            if (radius <= 0.0f) return;

            draw->PushClipRect(
                    ImVec2(center.x - radius, center.y - radius),
                    ImVec2(center.x + radius, center.y + radius),
                    true
            );

            const float maxRadius = 10.0f * VOXEL_SIZE; // zooms out only beyond this
                float displayRadius = maxRadius;

            for (const auto& form : forms) {
                displayRadius = std::max(
                        displayRadius,
                        glm::length(form.center) + form.getBoundingRadius());
            }

            const float pixels = std::max(0.0f, radius - 14.0f) /
                                 (displayRadius * 1.65f);

            const ImU32 guide = IM_COL32(120, 143, 160, 55);
            const ImU32 shape = IM_COL32(112, 209, 250, 255);
            const ImU32 motion = IM_COL32(137, 226, 190, 230);

            const auto project = [&](const glm::vec3& point) {
                return ImVec2(
                        center.x + (point.x - point.z) * 0.7071f * pixels,
                        center.y + (
                                           (point.x + point.z) * 0.3536f -
                                           point.y * 0.8660f
                                   ) * pixels
                );
            };

            glm::vec3 shapeOffset(0.0f);

            const auto line = [&](const glm::vec3& a, const glm::vec3& b,
                                  ImU32 color, float thickness) {
                draw->AddLine(
                        project(a + shapeOffset),
                        project(b + shapeOffset),
                        color,
                        thickness);
            };

            const auto box = [&](
                    const glm::vec3& half,
                    ImU32 color,
                    float thickness
            ) {
                glm::vec3 vertices[8];

                for (int i = 0; i < 8; ++i) {
                    vertices[i] = glm::vec3(
                            (i & 1) ? half.x : -half.x,
                            (i & 2) ? half.y : -half.y,
                            (i & 4) ? half.z : -half.z
                    );
                }

                for (int i = 0; i < 8; ++i) {
                    for (int axis = 0; axis < 3; ++axis) {
                        if ((i & (1 << axis)) == 0) {
                            line(
                                    vertices[i],
                                    vertices[i | (1 << axis)],
                                    color,
                                    thickness
                            );
                        }
                    }
                }
            };

            const auto ring = [&](
                    int plane,
                    float radius,
                    float offset,
                    ImU32 color
            ) {
                constexpr int segments = 48;
                constexpr float twoPi = 6.28318530718f;

                glm::vec3 previous(0.0f);

                for (int i = 0; i <= segments; ++i) {
                    const float angle =
                            twoPi * static_cast<float>(i) / segments;

                    const float a = std::cos(angle) * radius;
                    const float b = std::sin(angle) * radius;

                    const glm::vec3 point =
                            plane == 0 ? glm::vec3(a, offset, b) :
                            plane == 1 ? glm::vec3(a, b, offset) :
                            glm::vec3(offset, a, b);

                    if (i > 0) {
                        line(previous, point, color, 1.7f);
                    }

                    previous = point;
                }
            };

            box(glm::vec3(maxRadius), guide, 1.0f);

            for (const auto& form : forms) {
                shapeOffset = form.center;

            switch (form.type) {
                case FormationType::SPHERE:
                    ring(0, form.radius, 0.0f, shape);
                    ring(1, form.radius, 0.0f, shape);
                    ring(2, form.radius, 0.0f, shape);
                    break;

                case FormationType::HOLLOW_SPHERE:
                    ring(0, form.radius, 0.0f, shape);
                    ring(1, form.radius, 0.0f, shape);
                    ring(2, form.radius, 0.0f, shape);
                    ring(0, form.radius * form.innerRatio, 0.0f, shape);
                    ring(1, form.radius * form.innerRatio, 0.0f, shape);
                    ring(2, form.radius * form.innerRatio, 0.0f, shape);
                    break;

                case FormationType::WALL:
                case FormationType::PLATFORM:
                case FormationType::CUBE:
                    box(
                            glm::vec3(
                                    form.sizeX,
                                    form.sizeY,
                                    form.sizeZ
                            ) * 0.5f,
                            shape,
                            2.0f
                    );
                    break;

                case FormationType::CYLINDER: {
                    const float halfHeight = form.sizeY * 0.5f;

                    ring(0, form.radius, -halfHeight, shape);
                    ring(0, form.radius, halfHeight, shape);

                    constexpr int sides = 8;
                    constexpr float twoPi = 6.28318530718f;

                    for (int i = 0; i < sides; ++i) {
                        const float angle =
                                twoPi * static_cast<float>(i) / sides;

                        const float x = std::cos(angle) * form.radius;
                        const float z = std::sin(angle) * form.radius;

                        line(
                                glm::vec3(x, -halfHeight, z),
                                glm::vec3(x, halfHeight, z),
                                shape,
                                1.7f
                        );
                    }
                    break;
                }
                case FormationType::SPEAR: {
                    glm::vec3 u, v;
                    const glm::vec3 axis = glm::normalize(form.normal);
                    SpearGeometry::basis(axis, u, v);
                    const auto mesh = SpearGeometry::previewTriangles(); // position, normal
                    const auto place = [&](const glm::vec3& p) {
                        return (u * p.x + v * p.y) * (form.sizeX * 0.5f) + axis * (p.z * form.sizeZ);
                    };
                    for (std::size_t i = 0; i + 5 < mesh.size(); i += 6) {
                        const glm::vec3 a = place(mesh[i]), b = place(mesh[i + 2]), c = place(mesh[i + 4]);
                        line(a, b, shape, 1.0f);
                        line(b, c, shape, 1.0f);
                        line(c, a, shape, 1.0f);
                    }
                    break;
                }

                default:
                    break;
            }
            }
            const float trackWidth = std::max(0.0f, radius * 1.2f);
            const float left = center.x - trackWidth * 0.5f;
            const float right = center.x + trackWidth * 0.5f;
            const float y = center.y + radius - 6.0f;

            if (definition.motion == SpellMotion::Orbit) {
                const float orbitRadius = 4.0f + 3.0f *
                                                 (std::clamp(definition.orbitRange, 1.0f, 10.0f) - 1.0f) / 9.0f;

                const ImVec2 orbitCenter(center.x, y - orbitRadius);

                draw->AddCircle(orbitCenter, orbitRadius, motion, 24, 1.2f);
                draw->AddCircleFilled(orbitCenter, 1.5f, motion, 8);

                const float angle = static_cast<float>(ImGui::GetTime() * 1.5);

                draw->AddCircleFilled(
                        ImVec2(
                                orbitCenter.x + std::cos(angle) * orbitRadius,
                                orbitCenter.y + std::sin(angle) * orbitRadius),
                        2.5f,
                        motion,
                        12);
            } else if (definition.motion == SpellMotion::Projectile &&
                       trackWidth >= 20.0f) {
                draw->AddLine(ImVec2(left, y), ImVec2(right, y), motion, 1.5f);

                draw->AddLine(
                        ImVec2(right, y),
                        ImVec2(right - 6.0f, y - 4.0f),
                        motion,
                        1.5f);

                draw->AddLine(
                        ImVec2(right, y),
                        ImVec2(right - 6.0f, y + 4.0f),
                        motion,
                        1.5f);

                const float phase =
                        static_cast<float>(std::fmod(ImGui::GetTime() * 0.6, 1.0));

                draw->AddCircleFilled(
                        ImVec2(left + phase * trackWidth, y),
                        3.0f,
                        motion,
                        12);
            } else {
                draw->AddCircleFilled(ImVec2(center.x, y), 3.0f, motion, 12);
            }

            draw->PopClipRect();

            const ImVec2 mouse = ImGui::GetIO().MousePos;
            const float dx = mouse.x - center.x;
            const float dy = mouse.y - center.y;

            if (ImGui::IsWindowHovered() &&
                dx * dx + dy * dy < radius * radius) {
                const char* description =
                        definition.motion == SpellMotion::Orbit
                        ? "Orbit: around target"
                        : (definition.motion == SpellMotion::Projectile
                           ? "Projectile: cast direction"
                           : "Static: in place");

                ImGui::SetTooltip("Base size relative to maximum\n%s", description);
            }
        }

        void drawSpearHint(const SpellDefinition& p) {
            if (p.shape != SpellShape::Spear) return;
            ImGui::TextWrapped("Spear: size stops growing at scale %.1f. Extra scale makes it "
                               "harder and pierce deeper.", kSpearMaxScale);
            const float overflow = spearOverflow(p.scale);
            if (overflow > 1.0f) {
                ImGui::TextWrapped("Current bonus: +%.1f hardness, %.1fx pierce depth.",
                                   spearHardnessBonus(overflow), overflow);
            }
        }

        void drawEditor(SpellDefinition& p, int category) {
            static const char* castModes[] = {
                    "Standard", "Continuous", "Focused"
            };

            static const char* shapes[] = {
                    "Sphere", "Wall", "Platform", "Cube", "Cylinder", "Hollow Sphere", "Spear"
            };

            static const char* motions[] = {
                    "Static", "Projectile", "Orbit"
            };

            static const char* patterns[] = {
                    "Single", "Multi",  "Radial"
            };

            static const char* triggers[] = {
                    "None", "Timer", "Collisions", "Material"
            };

            static const char* reactions[] = {
                    "None", "Damage burst", "Explosion", "Convert", "Expand", "Cast"
            };

            static const char* materials[] = {
                    "Stone", "Earth", "Sand", "Rock", "Metal",
                    "Ice", "Crystal", "Flesh", "Eye", "Lava"
            };

            ImGui::PushItemWidth(-1.0f);

            switch (category) {
                case 0:
                    ImGui::TextUnformatted("CAST MODE");
                    ImGui::BeginDisabled();

                    choices("##cast", p.castMode, castModes);

                    ImGui::TextUnformatted("MASS / RADIUS");
                    ImGui::SliderFloat(
                            "##balance",
                            &p.massBias,
                            -1.0f,
                            1.0f,
                            "%.2f"
                    );

                    ImGui::EndDisabled();
                    ImGui::TextDisabled(
                            "Cast modes and mass balance are not implemented yet."
                    );

                    ImGui::TextUnformatted("SCALE");
                    ImGui::SliderFloat(
                            "##scale",
                            &p.scale,
                            0.5f,
                            30.0f,
                            "%.2f"
                    );
                    ImGui::TextDisabled(
                            "Be aware that large scale also increases cost of this spell."
                    );
                    drawSpearHint(p);

                    ImGui::Spacing();
                    ImGui::TextUnformatted("SOURCE MATERIALS");
                    ImGui::TextDisabled(
                            "One included material is gathered for each cast."
                    );
                    ImGui::TextDisabled(
                            "Fluid gathering is not implemented yet."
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
                    drawSpearHint(p);
                    if (p.shape == SpellShape::HollowSphere) {
                        ImGui::TextUnformatted("WALL THICKNESS");
                        ImGui::SliderFloat("##hollowThickness", &p.hollowThickness, 0.1f, 0.9f, "%.2f");
                    }
                    break;

                case 2:{
                    ImGui::TextUnformatted("MOVEMENT");
                    choices("##motion", p.motion, motions);

                    if (p.motion == SpellMotion::Orbit) {
                        ImGui::TextUnformatted("ORBIT RANGE");

                        ImGui::SliderFloat(
                                "##orbitRange",
                                &p.orbitRange,
                                1.0f,
                                10.0f,
                                "%.1f x radius");

                        ImGui::TextDisabled(
                                "Center to pattern midpoint: (range + 1) x copy radius.");
                    }

                    static const char *targets[] = {
                            "Player position",
                            "Free targeting",
                            "Enemy position",
                            "Snap to surface",
                            "Fixed distance"
                    };

                    ImGui::TextUnformatted("TARGETING");
                    choices("##targeting", p.targeting, targets);

                    if (p.targeting == TargetingType::FixedDistance) {
                        ImGui::TextUnformatted("DISTANCE");

                        ImGui::SliderFloat(
                                "##targetDistance",
                                &p.targetDistance,
                                5.0f,
                                700.0f,
                                "%.0f");
                    }

                    if (p.targeting == TargetingType::EnemyPosition) {
                        ImGui::TextDisabled(
                                "Nearest visible enemy within 30 degrees; otherwise free targeting.");
                    }

                    if (p.targeting == TargetingType::SnapToSurface) {
                        ImGui::TextDisabled(
                                "Search near the free target; otherwise use the free target.");
                    }

                    break;
            }
                case 3:
                    ImGui::TextUnformatted("CAST PATTERN");
                    choices("##pattern", p.pattern, patterns);

                    if (p.pattern == SpellPattern::Multicast) {
                        ImGui::TextUnformatted("COPIES");
                        ImGui::SliderInt("##copies", &p.copies, 2, 5);

                        static const char* alignments[] = {
                                "Horizontal", "Vertical"
                        };

                        ImGui::TextUnformatted("ALIGNMENT");
                        choices("##alignment", p.alignment, alignments);
                    }
                    if (p.pattern == SpellPattern::Radial) {
                        ImGui::TextUnformatted("COPIES");
                        ImGui::SliderInt("##radialCopies", &p.radialCopies, 5, 25);
                        static const char* radialDirections[] = {"Outward", "Inward"};
                        ImGui::TextUnformatted("DIRECTION");
                        choices("##radialDirection", p.radialDirection, radialDirections);
                    }
                    ImGui::Checkbox("Mirror (second copy behind you)", &p.mirror);
                    ImGui::Checkbox("Sequence", &p.sequence);
                    if (p.sequence) {
                        ImGui::TextUnformatted("SHOTS");
                        ImGui::SliderInt("##sequenceSteps", &p.sequenceSteps, 2, 10);
                        ImGui::TextUnformatted("TIME BETWEEN SHOTS");
                        ImGui::SliderFloat("##sequenceInterval", &p.sequenceInterval, 0.05f, 1.0f, "%.2f s");
                    }
                    break;
                case 4: {
                    ImGui::TextUnformatted("MATERIAL STATE");
                    static const char* castStates[] = { "Solid", "Fluid" };
                    int fluid = p.state == SpellState::Fluid ? 1 : 0;
                    if (ImGui::Combo("##state", &fluid, castStates, 2)) {
                        p.state = fluid ? SpellState::Fluid : SpellState::Solid;
                    }
                    ImGui::TextDisabled(fluid
                                        ? "Passes through and slows. A third of the material cost."
                                        : "Blocks and damages on impact.");
                    break;
                }

                case 5: {
                    ImGui::TextUnformatted("TRIGGER");
                    choices("##trigger", p.trigger, triggers);

                    if (p.trigger == SpellTrigger::Timer) {
                        ImGui::TextUnformatted("DELAY");
                        ImGui::SliderFloat("##delay", &p.delay, 0.1f, 10.0f, "%.1f s");
                    } else if (p.trigger == SpellTrigger::Collisions) {
                        ImGui::TextUnformatted("COLLISIONS");
                        ImGui::SliderInt("##bounces", &p.bounces, 1, 10);
                        ImGui::TextWrapped("Fires early if the spell sticks or comes to rest.");
                    } else if (p.trigger == SpellTrigger::Material) {
                        ImGui::TextUnformatted("MATERIAL TO HIT");
                        ImGui::Combo("##triggerMaterial", &p.triggerMaterial, materials, IM_ARRAYSIZE(materials));
                    }

                    ImGui::Spacing();
                    ImGui::TextUnformatted("EFFECT");
                    choices("##reaction", p.reaction, reactions);

                    switch (p.reaction) {
                        case SpellReaction::DamageBurst:
                            ImGui::TextWrapped("Damages enemies and you. Terrain stays intact.");
                            break;
                        case SpellReaction::Explosion:
                            ImGui::TextWrapped("Destroys terrain and damages enemies and you.");
                            break;
                        case SpellReaction::Convert:
                            ImGui::TextWrapped("Turns nearby solid terrain into fluid.");
                            break;
                        case SpellReaction::Expand:
                            ImGui::TextWrapped("Fills nearby empty space with fluid.");
                            break;
                        case SpellReaction::Cast:
                            ImGui::PushID("cast");
                            ImGui::TextUnformatted("CAST FORM");
                            choices("##castShape", p.castShape, shapes);
                            ImGui::TextUnformatted("CAST SCALE");
                            ImGui::SliderFloat("##castScale", &p.castScale, 0.1f, 5.0f, "%.2f");
                            ImGui::TextUnformatted("CAST MOVEMENT");
                            choices("##castMotion", p.castMotion, motions);
                            ImGui::PopID();
                            break;
                        default:
                            break;
                    }

                    if (p.reaction != SpellReaction::None && p.reaction != SpellReaction::Cast) {
                        ImGui::TextDisabled("Effect radius: %.0f", spellEffectRadius(
                                p, p.pattern == SpellPattern::Radial ? p.radialCopies :
                                   p.pattern == SpellPattern::Multicast ? p.copies : 1));
                    }
                    if (p.motion == SpellMotion::Static) {
                        ImGui::TextWrapped("Static: a Spell Anchor sits inside the construct and carries "
                                           "the trigger. Collisions and material count hits by your "
                                           "spell projectiles.");
                    }
                    break;
                }
            }

            ImGui::PopItemWidth();
        }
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
        const char* slotsLabel = "SELECT SPELL SLOT";
        const float labelWidth = ImGui::CalcTextSize(slotsLabel).x;
        const float availableWidth = ImGui::GetContentRegionAvail().x;

        ImGui::SetCursorPosX(
                ImGui::GetCursorPosX() + std::max(0.0f, (availableWidth - labelWidth) * 0.5f)
        );
        ImGui::TextDisabled("%s", slotsLabel);

        const float slotSpacing = ImGui::GetStyle().ItemSpacing.x;
        const float slotWidth = std::min(
                180.0f,
                std::max(1.0f, (availableWidth - slotSpacing * 2.0f) / 3.0f)
        );

        const float slotsWidth = slotWidth * 3.0f + slotSpacing * 2.0f;
        ImGui::SetCursorPosX(
                ImGui::GetCursorPosX() + std::max(0.0f, (availableWidth - slotsWidth) * 0.5f)
        );

        for (std::size_t i = 0; i < loadout.size(); ++i) {
            if (i != 0) ImGui::SameLine();

            char label[32];
            static const char* keys[] = {"RMB", "R", "F"};

            std::snprintf(
                    label,
                    sizeof(label),
                    "SPELL %zu (%s)",
                    i + 1,
                    keys[i]
            );

            if (ImGui::Selectable(
                    label,
                    selectedPreset == i,
                    0,
                    ImVec2(145.0f, 26.0f)
            )) {
                if (selectedPreset != i) {
                    selectedPreset = i;
                    selectedCategory = -1;
                    zoom = 0.0f;
                }
            }
        }

        SpellDefinition& current = loadout[selectedPreset];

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

        const float footerHeight = ImGui::GetFrameHeightWithSpacing() * 2.0f;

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

        drawFormationPreview(
                current,
                slotsDraw,
                center,
                std::max(0.0f, orbit - nodeRadius - 5.0f)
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

        const float gap = ImGui::GetStyle().ItemSpacing.x;
        const float padding = ImGui::GetStyle().FramePadding.x * 2.0f;

        const float prevDisciplineWidth =
                ImGui::CalcTextSize("< Previous discipline").x + padding;
        const float nextDisciplineWidth =
                ImGui::CalcTextSize("Next discipline >").x + padding;

        ImGui::SetCursorPosX(
                std::max(
                        ImGui::GetCursorPosX(),
                        ImGui::GetWindowContentRegionMax().x -
                        prevDisciplineWidth - gap - nextDisciplineWidth
                )
        );

        ImGui::BeginDisabled(selectedCategory <= 0);
        if (ImGui::Button(
                "< Previous discipline",
                ImVec2(prevDisciplineWidth, 0.0f)
        )) {
            --selectedCategory;
            zoom = 0.0f;
        }
        ImGui::EndDisabled();

        ImGui::SameLine();

        ImGui::BeginDisabled(selectedCategory >= 5);
        if (ImGui::Button(
                "Next discipline >",
                ImVec2(nextDisciplineWidth, 0.0f)
        )) {
            ++selectedCategory;
            zoom = 0.0f;
        }
        ImGui::EndDisabled();

        const float prevSpellWidth =
                ImGui::CalcTextSize("< Previous spell").x + padding;
        const float nextSpellWidth =
                ImGui::CalcTextSize("Next spell >").x + padding;

        ImGui::BeginDisabled(selectedPreset == 0);
        if (ImGui::Button("< Previous spell", ImVec2(prevSpellWidth, 0.0f))) {
            --selectedPreset;
            selectedCategory = -1;
            zoom = 0.0f;
        }
        ImGui::EndDisabled();

        ImGui::SameLine();
        ImGui::SetCursorPosX(
                std::max(
                        ImGui::GetCursorPosX(),
                        ImGui::GetWindowContentRegionMax().x - nextSpellWidth
                )
        );

        ImGui::BeginDisabled(selectedPreset + 1 >= loadout.size());
        if (ImGui::Button("Next spell >", ImVec2(nextSpellWidth, 0.0f))) {
            ++selectedPreset;
            selectedCategory = -1;
            zoom = 0.0f;
        }
        ImGui::EndDisabled();

        ImGui::EndChild();

        const ResolvedSpellDefinition preview = resolveSpellDefinition(
                current,
                glm::vec3(0),
                glm::vec3(0, 0, -1)
        );

        std::vector<FormationParams> previewForms;
        for (const SpellShot& shot : spellShots(preview, glm::vec3(0, 0, -1)))
            previewForms.push_back(shot.formation);
        const int voxelCost = std::max(
                spellVoxelCost(preview.formation, preview.materialCostScale),
                spellVolumeCost(previewForms, preview.materialCostScale));

        ImGui::Separator();

        ImGui::TextDisabled(
                "BASE SPELL PROFILE / EXCLUDES ENVIRONMENT BONUSES"
        );

        if (current.motion == SpellMotion::Orbit) {
            ImGui::Text(
                    "Bounding radius: %.1f  |  Orbit speed: 0.8 rad/s  |  Voxel limit: %d",
                    preview.formation.getBoundingRadius(),
                    voxelCost);
        } else {
            ImGui::Text(
                    "Bounding radius: %.1f  |  Launch speed: %.1f  |  Voxel limit: %d",
                    preview.formation.getBoundingRadius(),
                    preview.launchSpeed,
                    voxelCost);
        }

        ImGui::TextDisabled(
                "Mass depends on collected material. Hold the cast key to preview."
        );

        if (!preview.hasSourceMaterials) {
            ImGui::TextColored(
                    ImVec4(1.0f, 0.4f, 0.3f, 1.0f),
                    "Enable at least one source material."
            );
        }

        ImGui::EndChild();
    }
}