//
// All Rights Reserved by Lauro Schmeiser
//

#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <glm/glm.hpp>

namespace gl3 {

    class SpearGeometry {
    public:
        SpearGeometry(
                const glm::vec3& center,
                const glm::vec3& direction,
                float length,
                float baseRadius
        )
                : center_(center),
                  length_(length),
                  radius_(baseRadius)
        {
            const auto finiteVec = [](const glm::vec3& v) {
                return std::isfinite(v.x) &&
                       std::isfinite(v.y) &&
                       std::isfinite(v.z);
            };

            const float directionLength = glm::length(direction);

            if (!finiteVec(center) ||
                !finiteVec(direction) ||
                !std::isfinite(directionLength) ||
                directionLength <= 1e-6f ||
                !std::isfinite(length) ||
                !std::isfinite(baseRadius) ||
                length <= 0.0f ||
                baseRadius <= 0.0f) {
                throw std::invalid_argument("Invalid spear geometry");
            }

            axis_ = direction / directionLength;
        }

        // Positive inside, negative outside. All parts stay within radius_ and +-length_/2.
        // Proportions are in (x / radius, y / radius, axial / length), same as previewTriangles().
        float density(const glm::vec3& point) const {
            const glm::vec3 local = point - center_;
            glm::vec3 u, v;
            basis(axis_, u, v);

            const float a = glm::dot(local, axis_);
            const float x = std::abs(glm::dot(local, u));   // blade width direction
            const float y = std::abs(glm::dot(local, v));   // blade thickness direction
            const float r = std::sqrt(x * x + y * y);
            const float L = length_;
            const float R = radius_;

            // Leaf blade with a diamond cross section
            const float a0 = 0.18f * L, am = 0.276f * L, tip = 0.5f * L;
            const float s = a < am ? glm::clamp((a - a0) / (am - a0), 0.0f, 1.0f)
                                   : glm::clamp((a - am) / (tip - am), 0.0f, 1.0f);
            const float w = std::max(R * (a < am ? glm::mix(0.42f, 1.0f, s) : 1.0f - s), 1e-3f);
            const float t = std::max(R * (a < am ? glm::mix(0.45f, 0.36f, s) : 0.36f * (1.0f - s)), 1e-3f);
            const float diamond = (1.0f - x / w - y / t) / std::sqrt(1.0f / (w * w) + 1.0f / (t * t));
            float d = std::min({diamond, a - a0, tip - a});

            // Shaft
            d = std::max(d, std::min({0.42f * R - r, a + 0.42f * L, 0.2f * L - a}));

            // Forward swept wings under the blade
            const float wingCentre = 0.18f * L + 0.06f * L * x / R;
            d = std::max(d, std::min({0.95f * R - x, 0.35f * R - y, 0.035f * L - std::abs(a - wingCentre)}));

            // Grip ring
            d = std::max(d, std::min(0.6f * R - r, 0.03f * L - std::abs(a + 0.15f * L)));

            // Pointed pommel
            const float ha = 0.07f * L, hr = 0.75f * R;
            const float pommel = (1.0f - std::abs(a + 0.43f * L) / ha - (x + y) / hr) /
                                 std::sqrt(1.0f / (ha * ha) + 2.0f / (hr * hr));
            return std::max(d, pommel);
        }

        static void basis(const glm::vec3& axis, glm::vec3& u, glm::vec3& v) {
            const glm::vec3 ref = std::abs(axis.y) < 0.9f ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0);
            u = glm::normalize(glm::cross(axis, ref));
            v = glm::cross(axis, u);
        }

        // Unit spear along +Z (x, y in radii, z in lengths), position/normal pairs.
        static std::vector<glm::vec3> previewTriangles() {
            std::vector<glm::vec3> out;
            const auto tri = [&](const glm::vec3& a, const glm::vec3& b, const glm::vec3& c) {
                const glm::vec3 n = glm::normalize(glm::cross(b - a, c - a));
                for (const glm::vec3& p : {a, b, c}) { out.push_back(p); out.push_back(n); }
            };
            // Loft between two diamonds (half width w, half thickness t at height z)
            const auto loft = [&](float z0, float w0, float t0, float z1, float w1, float t1) {
                const glm::vec3 p[4] = {{w0, 0, z0}, {0, t0, z0}, {-w0, 0, z0}, {0, -t0, z0}};
                const glm::vec3 q[4] = {{w1, 0, z1}, {0, t1, z1}, {-w1, 0, z1}, {0, -t1, z1}};
                for (int i = 0; i < 4; ++i) {
                    const int j = (i + 1) % 4;
                    if (w0 > 0.0f) tri(p[i], p[j], w1 > 0.0f ? q[j] : q[0]);
                    if (w1 > 0.0f) tri(p[i], q[j], q[i]);
                }
            };
            loft(0.18f, 0.42f, 0.45f, 0.276f, 1.0f, 0.36f);   // blade
            loft(0.276f, 1.0f, 0.36f, 0.5f, 0.0f, 0.0f);
            loft(-0.42f, 0.42f, 0.42f, 0.2f, 0.42f, 0.42f);   // shaft
            loft(-0.18f, 0.6f, 0.6f, -0.12f, 0.6f, 0.6f);     // grip ring
            loft(-0.5f, 0.0f, 0.0f, -0.43f, 0.75f, 0.75f);    // pommel
            loft(-0.43f, 0.75f, 0.75f, -0.36f, 0.0f, 0.0f);
            for (float side : {-1.0f, 1.0f}) {                // wings
                const glm::vec3 a(0, 0, 0.145f), b(0, 0, 0.215f), c(0.95f * side, 0, 0.237f);
                for (float y : {-0.35f, 0.35f}) tri(a + glm::vec3(0, y, 0), c, b + glm::vec3(0, y, 0));
            }
            return out;
        }

        float boundingRadius() const {
            return std::sqrt(
                    length_ * length_ * 0.25f + radius_ * radius_
            );
        }

    private:
        glm::vec3 center_;
        glm::vec3 axis_;
        float length_;
        float radius_;
    };

}