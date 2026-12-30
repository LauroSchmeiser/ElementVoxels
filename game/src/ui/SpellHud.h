#pragma once
#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>
#include <glm/glm.hpp>

namespace gl3 {

    using SpellHudLines = std::vector<std::pair<glm::vec3, glm::vec3>>;

    inline void addHudWireframe(SpellHudLines& lines, const FormationParams& f) {
        const glm::vec3 c = f.center;
        const auto circle = [&](const glm::vec3& centre, const glm::vec3& u, const glm::vec3& v, float r) {
            for (int i = 0; i < 16; ++i) {
                const float a = 6.2831853f * i / 16.0f, b = 6.2831853f * (i + 1) / 16.0f;
                lines.push_back({centre + (u * std::cos(a) + v * std::sin(a)) * r,
                                 centre + (u * std::cos(b) + v * std::sin(b)) * r});
            }
        };
        const glm::vec3 x(1, 0, 0), y(0, 1, 0), z(0, 0, 1);

        switch (f.type) {
            case FormationType::CUBE:
            case FormationType::WALL:
            case FormationType::PLATFORM: {
                glm::vec3 r = x, u = y, n = z;
                if (f.type != FormationType::CUBE) {
                    n = f.normal;
                    r = glm::normalize(glm::cross(n, f.up));
                    u = glm::normalize(glm::cross(r, n));
                }
                const glm::vec3 h(f.sizeX * 0.5f, f.sizeY * 0.5f, f.sizeZ * 0.5f);
                const auto corner = [&](int i) {
                    return c + r * (i & 1 ? h.x : -h.x) + u * (i & 2 ? h.y : -h.y) + n * (i & 4 ? h.z : -h.z);
                };
                for (int i = 0; i < 8; ++i)
                    for (int bit : {1, 2, 4})
                        if (!(i & bit)) lines.push_back({corner(i), corner(i | bit)});
                break;
            }
            case FormationType::CYLINDER: {
                const glm::vec3 half = y * (f.sizeY * 0.5f);
                circle(c + half, x, z, f.radius);
                circle(c - half, x, z, f.radius);
                for (const glm::vec3& side : {x, -x, z, -z})
                    lines.push_back({c - half + side * f.radius, c + half + side * f.radius});
                break;
            }
            case FormationType::SPEAR: {
                const glm::vec3 axis = glm::normalize(f.normal);
                glm::vec3 u, v;
                SpearGeometry::basis(axis, u, v);
                const auto mesh = SpearGeometry::previewTriangles();
                const auto place = [&](const glm::vec3& p) {
                    return c + (u * p.x + v * p.y) * (f.sizeX * 0.5f) + axis * (p.z * f.sizeZ);
                };
                for (std::size_t i = 0; i + 5 < mesh.size(); i += 6) {
                    lines.push_back({place(mesh[i]), place(mesh[i + 2])});
                    lines.push_back({place(mesh[i + 2]), place(mesh[i + 4])});
                }
                break;
            }
            default:
                circle(c, x, y, f.radius);
                circle(c, x, z, f.radius);
                circle(c, y, z, f.radius);
                if (f.type == FormationType::HOLLOW_SPHERE) circle(c, x, z, f.radius * f.innerRatio);
                break;
        }
    }

    // One slot: isometric preview of all copies, key on top, name below
    inline void drawSpellHudSlot(ImDrawList* draw, const ImVec2& pos, float size,
                                 const std::vector<FormationParams>& formations,
                                 const std::string& key, const std::string& name,
                                 const std::string& combo, ImU32 color, bool held) {
        const ImVec2 end(pos.x + size, pos.y + size);
        draw->AddRectFilled(pos, end, IM_COL32(12, 14, 22, 170), 8.0f);
        draw->AddRect(pos, end, held ? color : IM_COL32(120, 130, 150, 160), 8.0f, 0, held ? 3.0f : 1.0f);

        SpellHudLines lines;
        for (const FormationParams& f : formations) addHudWireframe(lines, f);

        // fixed three-quarter view
        const auto project = [](const glm::vec3& p) {
            const float x = p.x * 0.766f - p.z * 0.643f;
            const float depth = p.x * 0.643f + p.z * 0.766f;
            return ImVec2(x, -(p.y * 0.906f - depth * 0.423f));
        };
        ImVec2 lo(1e9f, 1e9f), hi(-1e9f, -1e9f);
        for (const auto& line : lines) {
            for (const ImVec2 p : {project(line.first), project(line.second)}) {
                lo = ImVec2(std::min(lo.x, p.x), std::min(lo.y, p.y));
                hi = ImVec2(std::max(hi.x, p.x), std::max(hi.y, p.y));
            }
        }
        if (!lines.empty()) {
            const float extent = std::max({hi.x - lo.x, hi.y - lo.y, 0.001f});
            const float scale = size * 0.6f / extent;
            const ImVec2 middle((lo.x + hi.x) * 0.5f, (lo.y + hi.y) * 0.5f);
            const auto screen = [&](const glm::vec3& p) {
                const ImVec2 q = project(p);
                return ImVec2(pos.x + size * 0.5f + (q.x - middle.x) * scale,
                              pos.y + size * 0.52f + (q.y - middle.y) * scale);
            };
            for (const auto& line : lines) draw->AddLine(screen(line.first), screen(line.second), color, 1.0f);
        }

        const auto centred = [&](const std::string& text, float y, ImU32 textColor) {
            const ImVec2 t = ImGui::CalcTextSize(text.c_str());
            draw->AddText(ImVec2(pos.x + (size - t.x) * 0.5f, y), textColor, text.c_str());
        };
        centred("[" + key + "]", pos.y + 4.0f, IM_COL32(255, 255, 255, 255));
        centred(name, end.y - 18.0f, IM_COL32(210, 215, 225, 255));
        if (!combo.empty()) centred(combo, pos.y - 18.0f, color);
    }
}
