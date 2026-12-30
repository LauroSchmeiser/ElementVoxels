#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include "glm/glm.hpp"

// Collision against the same iso-surface (density = 0) that gets rendered.
// Cells are split into 6 tetrahedra, so no lookup tables are needed and thin
// shapes still produce triangles, whatever scale their densities have.
// Field: float(const glm::ivec3& corner) returns the density at corner * cell.
namespace gl3::voxelcollision {

    struct Triangle { glm::vec3 a, b, c, n; };   // n points from solid to air

    inline void addTriangle(std::vector<Triangle>& out, const glm::vec3& a, const glm::vec3& b,
                            const glm::vec3& c, const glm::vec3& outward) {
        glm::vec3 n = glm::cross(b - a, c - a);
        const float len = glm::length(n);
        if (len < 1e-7f) return;
        n /= len;
        if (glm::dot(n, outward) < 0.0f) n = -n;
        out.push_back({a, b, c, n});
    }

    template <typename Field>
    std::vector<Triangle> gather(const Field& field, float cell, const glm::vec3& lo, const glm::vec3& hi) {
        static const int tets[6][4] = {{0,1,3,7},{0,1,5,7},{0,2,3,7},{0,2,6,7},{0,4,5,7},{0,4,6,7}};
        const glm::ivec3 from(glm::floor(lo / cell));
        const glm::ivec3 to(glm::floor(hi / cell));
        std::vector<Triangle> out;

        for (int x = from.x; x <= to.x; ++x)
        for (int y = from.y; y <= to.y; ++y)
        for (int z = from.z; z <= to.z; ++z) {
            float d[8];
            glm::vec3 p[8];
            int solid = 0;
            for (int i = 0; i < 8; ++i) {
                const glm::ivec3 c(x + (i & 1), y + ((i >> 1) & 1), z + ((i >> 2) & 1));
                d[i] = field(c);
                p[i] = glm::vec3(c) * cell;
                if (d[i] > 0.0f) ++solid;
            }
            if (solid == 0 || solid == 8) continue;

            for (const auto& t : tets) {
                int in[4], air[4], ni = 0, na = 0;
                for (int k = 0; k < 4; ++k) {
                    if (d[t[k]] > 0.0f) in[ni++] = t[k]; else air[na++] = t[k];
                }
                if (ni == 0 || na == 0) continue;

                glm::vec3 inCentre(0.0f), airCentre(0.0f);
                for (int k = 0; k < ni; ++k) inCentre += p[in[k]] / float(ni);
                for (int k = 0; k < na; ++k) airCentre += p[air[k]] / float(na);
                const glm::vec3 outward = airCentre - inCentre;

                const auto cut = [&](int s, int a) {
                    return p[s] + (p[a] - p[s]) * (d[s] / (d[s] - d[a]));
                };
                if (ni == 1) {
                    addTriangle(out, cut(in[0], air[0]), cut(in[0], air[1]), cut(in[0], air[2]), outward);
                } else if (na == 1) {
                    addTriangle(out, cut(in[0], air[0]), cut(in[1], air[0]), cut(in[2], air[0]), outward);
                } else {
                    const glm::vec3 ac = cut(in[0], air[0]), ad = cut(in[0], air[1]);
                    const glm::vec3 bc = cut(in[1], air[0]), bd = cut(in[1], air[1]);
                    addTriangle(out, ac, ad, bd, outward);
                    addTriangle(out, ac, bd, bc, outward);
                }
            }
        }
        return out;
    }

    // Exactly the interpolation the triangles above come from
    template <typename Field>
    bool isInside(const Field& field, float cell, const glm::vec3& point) {
        const glm::vec3 g = point / cell;
        const glm::ivec3 base(glm::floor(g));
        const glm::vec3 f = g - glm::vec3(base);
        int order[3] = {0, 1, 2};
        std::sort(order, order + 3, [&](int a, int b) { return f[a] > f[b]; });

        glm::ivec3 corner = base;
        float previous = field(corner);
        float value = previous;
        for (int k = 0; k < 3; ++k) {
            corner[order[k]] += 1;
            const float next = field(corner);
            value += f[order[k]] * (next - previous);
            previous = next;
        }
        return value > 0.0f;
    }

    inline glm::vec3 closestOnTriangle(const glm::vec3& p, const Triangle& t) {
        const glm::vec3 ab = t.b - t.a, ac = t.c - t.a, ap = p - t.a;
        const float d1 = glm::dot(ab, ap), d2 = glm::dot(ac, ap);
        if (d1 <= 0.0f && d2 <= 0.0f) return t.a;
        const glm::vec3 bp = p - t.b;
        const float d3 = glm::dot(ab, bp), d4 = glm::dot(ac, bp);
        if (d3 >= 0.0f && d4 <= d3) return t.b;
        const float vc = d1 * d4 - d3 * d2;
        if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) return t.a + ab * (d1 / (d1 - d3));
        const glm::vec3 cp = p - t.c;
        const float d5 = glm::dot(ab, cp), d6 = glm::dot(ac, cp);
        if (d6 >= 0.0f && d5 <= d6) return t.c;
        const float vb = d5 * d2 - d1 * d6;
        if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) return t.a + ac * (d2 / (d2 - d6));
        const float va = d3 * d6 - d5 * d4;
        if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f)
            return t.b + (t.c - t.b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
        const float denom = 1.0f / (va + vb + vc);
        return t.a + ab * (vb * denom) + ac * (vc * denom);
    }

    // Deepest contact of a capsule (segment a-b, radius r). a == b gives a sphere.
    template <typename Field>
    bool capsuleContact(const Field& field, float cell, const glm::vec3& a, const glm::vec3& b,
                        float r, const glm::vec3& up, glm::vec3& outNormal, float& outDepth) {
        const auto triangles = gather(field, cell, glm::min(a, b) - r, glm::max(a, b) + r);

        // Sample the segment finely enough for a capsule this size
        const float length = glm::length(b - a);
        const int samples = std::max(1, static_cast<int>(std::ceil(length / (0.25f * r))));
        float best = 0.0f;
        bool anyInside = false;

        for (int i = 0; i <= samples; ++i) {
            const glm::vec3 q = a + (b - a) * (float(i) / float(samples));
            float nearest = std::numeric_limits<float>::max();
            glm::vec3 nearestPoint(0.0f), nearestNormal = up;
            for (const Triangle& t : triangles) {
                const glm::vec3 c = closestOnTriangle(q, t);
                const float dist = glm::length(q - c);
                if (dist < nearest) { nearest = dist; nearestPoint = c; nearestNormal = t.n; }
            }
            const bool inside = isInside(field, cell, q);
            anyInside = anyInside || inside;
            if (nearest > r) continue;

            float depth;
            glm::vec3 normal = nearestNormal;
            if (inside) {
                depth = r + nearest;
                if (nearest > 1e-4f) normal = (nearestPoint - q) / nearest;
            } else {
                depth = r - nearest;
                if (nearest > 1e-4f) normal = (q - nearestPoint) / nearest;
            }
            if (depth > best) { best = depth; outNormal = normal; }
        }

        if (best <= 0.0f && anyInside) {   // buried with no surface in reach
            best = r;
            outNormal = up;
        }
        outDepth = best;
        return best > 0.0f;
    }

    // Nearest surface under a sphere that is flat enough to stand on
    template <typename Field>
    bool support(const Field& field, float cell, const glm::vec3& centre, float reach,
                 const glm::vec3& up, float minDot, glm::vec3& outPoint, glm::vec3& outNormal,
                 float& outDistance) {
        float best = reach;
        bool found = false;
        for (const Triangle& t : gather(field, cell, centre - reach, centre + reach)) {
            const glm::vec3 c = closestOnTriangle(centre, t);
            const float dist = glm::length(centre - c);
            if (dist > best || dist < 1e-4f || glm::dot(t.n, up) <= 0.0f) continue;
            const glm::vec3 n = (centre - c) / dist;
            if (glm::dot(n, up) < minDot) continue;
            best = dist; outPoint = c; outNormal = n; outDistance = dist; found = true;
        }
        return found;
    }

    template <typename Field>
    bool averageNormal(const Field& field, float cell, const glm::vec3& point, float reach, glm::vec3& out) {
        glm::vec3 sum(0.0f);
        for (const Triangle& t : gather(field, cell, point - reach, point + reach)) {
            if (glm::length(point - closestOnTriangle(point, t)) > reach) continue;
            sum += t.n * glm::length(glm::cross(t.b - t.a, t.c - t.a));   // area weighted
        }
        if (glm::length(sum) < 1e-5f) return false;
        out = glm::normalize(sum);
        return true;
    }
}
