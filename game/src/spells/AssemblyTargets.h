#pragma once
// Where the flying voxels of a spell go: a closed shell of cubes over the finished shape.
// Works for anything FormationParams::evaluate describes. Include after SpellEffect.h.
#include <algorithm>
#include <cmath>
#include <vector>
#include <glm/glm.hpp>

namespace gl3 {

    struct AssemblyPlan {
        std::vector<glm::vec3> targets;   // bottom to top, at most the requested count
        float cubeSize = 1.0f;            // edge length that closes the surface
    };

    namespace detail {
        // Surface cells of the shape on a lattice with the given spacing
        inline std::vector<glm::vec3> surfaceCells(const FormationParams& shape, float spacing) {
            const float reach = shape.getBoundingRadius() + spacing;
            const int n = static_cast<int>(std::ceil(reach / spacing));
            const int side = 2 * n + 1;
            std::vector<char> solid(static_cast<std::size_t>(side) * side * side, 0);
            const auto index = [side](int x, int y, int z) {
                return (static_cast<std::size_t>(x) * side + y) * side + z;
            };
            const auto point = [&](int x, int y, int z) {
                return shape.center + glm::vec3(x - n, y - n, z - n) * spacing;
            };
            // the margin keeps parts thinner than the spacing
            for (int x = 0; x < side; ++x)
                for (int y = 0; y < side; ++y)
                    for (int z = 0; z < side; ++z)
                        solid[index(x, y, z)] = shape.evaluate(point(x, y, z)) >= -0.35f * spacing;

            std::vector<glm::vec3> cells;
            for (int y = 1; y < side - 1; ++y)   // bottom to top
                for (int x = 1; x < side - 1; ++x)
                    for (int z = 1; z < side - 1; ++z) {
                        if (!solid[index(x, y, z)]) continue;
                        const bool enclosed =
                                solid[index(x - 1, y, z)] && solid[index(x + 1, y, z)] &&
                                solid[index(x, y - 1, z)] && solid[index(x, y + 1, z)] &&
                                solid[index(x, y, z - 1)] && solid[index(x, y, z + 1)];
                        if (!enclosed) cells.push_back(point(x, y, z));
                    }
            return cells;
        }
    }

    inline AssemblyPlan planAssembly(const FormationParams& shape, std::size_t count) {
        AssemblyPlan plan;
        if (count == 0) return plan;

        const float radius = std::max(shape.getBoundingRadius(), 0.1f);
        const float minSpacing = radius / 40.0f;   // bounds the work
        float spacing = std::max(minSpacing, radius * std::sqrt(8.0f / static_cast<float>(count)));

        // surface cell count scales with 1 / spacing^2
        for (int i = 0; i < 4; ++i) {
            const std::size_t found = detail::surfaceCells(shape, spacing).size();
            const float ratio = found ? std::sqrt(found / (0.9f * count)) : 0.5f;
            spacing = std::max(minSpacing, spacing * ratio);
        }
        plan.targets = detail::surfaceCells(shape, spacing);
        for (int i = 0; i < 12 && plan.targets.size() > count; ++i) {
            spacing *= 1.08f;
            plan.targets = detail::surfaceCells(shape, spacing);
        }
        if (plan.targets.empty()) plan.targets.push_back(shape.center);
        if (plan.targets.size() > count) plan.targets.resize(count);
        plan.cubeSize = spacing * 1.05f;
        return plan;
    }
}
