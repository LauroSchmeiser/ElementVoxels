#pragma once
#include "../rendering/VoxelStructures.h"
#include "../physics/DestructibleObject.h"
#include "../physics/VoxelPhysicsBody.h"
#include "SpearGeometry.h"
#include "SpellPayload.h"
#include <memory>

namespace gl3 {
////------------Spell-Systen-------------------------------------------

struct AnimatedVoxel {
    uint64_t id = 0;
    glm::vec3 currentPos;
    glm::vec3 targetPos;
    glm::vec3 velocity;
    glm::vec3 color;
    glm::vec3 originalVoxelPos;
    glm::vec3 normal;
    float animationSpeed = 3.0f;
    bool isAnimating = false;
    bool hasArrived = false;
};

enum class FormationType {
    SPHERE,
    PLATFORM,
    WALL,
    CUBE,
    PYRAMID,
    CYLINDER,
    HOLLOW_SPHERE,
    SPEAR,
    CUSTOM_SDF
};
typedef float (*SDFFunction)(const glm::vec3& p, void* userData);

struct FormationParams {
    FormationType type = FormationType::SPHERE;

    glm::vec3 center;
    glm::vec3 normal;
    glm::vec3 up;
    float sizeX = 1.0f;
    float sizeY = 1.0f;
    float sizeZ = 1.0f;
    float radius = 1.0f;
    float innerRatio = 0.5f;
    float hardnessBonus = 0.0f;     // spear only: from scale above the size cap
    float pierceMultiplier = 1.0f;
    std::shared_ptr<const SpellPayload> payload;   // trigger + effect, may be null
    bool childCast = false;                        // spawned by a trigger
    bool fluid = false;

    SDFFunction customSDF = nullptr;
    void *customUserData = nullptr; // Optional user data

    glm::mat4 transform = glm::mat4(1.0f);

    static FormationParams Sphere(const glm::vec3 &center, float radius) {
        FormationParams params;
        params.type = FormationType::SPHERE;
        params.center = center;
        params.radius = radius;
        return params;
    }

    static FormationParams HollowSphere(const glm::vec3 &center, float radius, float innerRatio = 0.5f) {
        FormationParams params;
        params.type = FormationType::HOLLOW_SPHERE;
        params.center = center;
        params.radius = radius;
        params.innerRatio = innerRatio;
        return params;
    }

    static FormationParams Platform(const glm::vec3 &center, const glm::vec3 &normal,
                                    float width, float depth, float thickness = 0.5f) {
        FormationParams params;
        params.type = FormationType::PLATFORM;
        params.center = center;
        params.normal = glm::normalize(normal);
        params.sizeX = width;
        params.sizeY = thickness;
        params.sizeZ = depth;

        glm::vec3 up = glm::abs(params.normal.y) > 0.9f ?
                       glm::vec3(0.0f, 0.0f, 1.0f) :
                       glm::vec3(0.0f, 1.0f, 0.0f);
        params.up = glm::normalize(glm::cross(params.normal, glm::cross(up, params.normal)));
        return params;
    }

    static FormationParams Wall(const glm::vec3 &center, const glm::vec3 &normal,
                                float width, float height, float thickness = 0.5f) {
        FormationParams params;
        params.type = FormationType::WALL;
        params.center = center;
        params.normal = glm::normalize(normal);
        params.sizeX = width;
        params.sizeY = height;
        params.sizeZ = thickness;

        glm::vec3 up(0.0f, 1.0f, 0.0f);
        if (glm::abs(glm::dot(normal, up)) > 0.9f) {
            up = glm::vec3(0.0f, 0.0f, 1.0f);
        }
        params.up = glm::normalize(up);
        return params;
    }

    static FormationParams Cube(const glm::vec3 &center, const glm::vec3 &size) {
        FormationParams params;
        params.type = FormationType::CUBE;
        params.center = center;
        params.sizeX = size.x;
        params.sizeY = size.y;
        params.sizeZ = size.z;
        return params;
    }

    static FormationParams Cylinder(const glm::vec3 &center, float radius, float height) {
        FormationParams params;
        params.type = FormationType::CYLINDER;
        params.center = center;
        params.radius = radius;
        params.sizeY = height;
        return params;
    }

    static FormationParams Spear(
            const glm::vec3& center,
            const glm::vec3& direction,
            float length,
            float baseRadius
    ) {
        SpearGeometry geometry(center, direction, length, baseRadius);

        FormationParams params;
        params.type = FormationType::SPEAR;
        params.center = center;
        params.normal = glm::normalize(direction);
        params.sizeX = baseRadius * 2.0f;
        params.sizeY = baseRadius * 2.0f;
        params.sizeZ = length;
        glm::vec3 unused;
        SpearGeometry::basis(params.normal, unused, params.up);
        return params;
    }

    // Evaluate the SDF at a point
    float evaluate(const glm::vec3 &p) const {
        glm::vec3 localP = p - center;

        switch (type) {
            case FormationType::SPHERE:
                return sphereSDF(localP);
            case FormationType::HOLLOW_SPHERE: {
                const float l = glm::length(localP);
                return glm::min(radius - l, l - radius * innerRatio);
            }
            case FormationType::PLATFORM:
                return platformSDF(localP);
            case FormationType::WALL:
                return wallSDF(localP);
            case FormationType::CUBE:
                return cubeSDF(localP);
            case FormationType::PYRAMID:
                return pyramidSDF(localP);
            case FormationType::CYLINDER:
                return cylinderSDF(localP);
            case FormationType::SPEAR:
                return SpearGeometry(center, normal, sizeZ, sizeX * 0.5f).density(p);
            case FormationType::CUSTOM_SDF:
                if (customSDF) {
                    return customSDF(p, customUserData);
                }
                return 1.0f;
            default:
                return sphereSDF(localP);
        }
    }

    // Get bounding radius for culling
    float getBoundingRadius() const {
        switch (type) {
            case FormationType::SPHERE:
                return radius;
            case FormationType::HOLLOW_SPHERE:
                return radius;
            case FormationType::PLATFORM:
                return glm::length(glm::vec3(sizeX, sizeY, sizeZ)) * 0.5f;
            case FormationType::WALL:
                return glm::length(glm::vec3(sizeX, sizeY, sizeZ)) * 0.5f;
            case FormationType::CUBE:
                return glm::length(glm::vec3(sizeX, sizeY, sizeZ)) * 0.5f;
            case FormationType::CYLINDER:
                return glm::length(glm::vec3(radius, sizeY * 0.5f, radius));
            case FormationType::SPEAR:
                return SpearGeometry(center, normal, sizeZ, sizeX * 0.5f).boundingRadius();
            default:
                return glm::max(sizeX, glm::max(sizeY, sizeZ)) * 0.5f;
        }
    }

private:
    float sphereSDF(const glm::vec3 &p) const {
        return radius - glm::length(p);
    }

    float platformSDF(const glm::vec3 &p) const {
        glm::mat3 rotation = buildRotationMatrix(normal, up);
        glm::vec3 rotated = glm::transpose(rotation) * p;

        glm::vec3 halfSize = glm::vec3(sizeX, sizeY, sizeZ) * 0.5f;
        glm::vec3 q = glm::abs(rotated) - halfSize;
        float outside = glm::length(glm::max(q, glm::vec3(0.0f)));
        float inside = glm::min(glm::max(q.x, glm::max(q.y, q.z)), 0.0f);
        return -(outside + inside);
    }

    float wallSDF(const glm::vec3 &p) const {
        glm::mat3 rotation = buildRotationMatrix(normal, up);
        glm::vec3 rotated = glm::transpose(rotation) * p;

        glm::vec3 halfSize = glm::vec3(sizeX, sizeY, sizeZ) * 0.5f;
        glm::vec3 q = glm::abs(rotated) - halfSize;
        float outside = glm::length(glm::max(q, glm::vec3(0.0f)));
        float inside = glm::min(glm::max(q.x, glm::max(q.y, q.z)), 0.0f);
        return -(outside + inside);
    }

    float cubeSDF(const glm::vec3 &p) const {
        glm::vec3 halfSize = glm::vec3(sizeX, sizeY, sizeZ) * 0.5f;
        glm::vec3 q = glm::abs(p) - halfSize;
        float outside = glm::length(glm::max(q, glm::vec3(0.0f)));
        float inside = glm::min(glm::max(q.x, glm::max(q.y, q.z)), 0.0f);
        return -(outside + inside);
    }

    float pyramidSDF(const glm::vec3 &p) const {
        float h = sizeY;
        float halfBase = sizeX * 0.5f;

        glm::vec2 q = glm::vec2(glm::length(glm::vec2(p.x, p.z)), p.y);
        float a = q.x - glm::min(q.x, (h - q.y) * (halfBase / h));
        float b = glm::max(q.x + q.y - h, 0.0f);
        float val = glm::sqrt(a * a + b * b) * glm::sign(q.x - halfBase);
        return -val;
    }

    float cylinderSDF(const glm::vec3 &p) const {
        glm::vec2 d = glm::abs(glm::vec2(glm::length(glm::vec2(p.x, p.z)), p.y)) -
                      glm::vec2(radius, sizeY * 0.5f);
        float outside = glm::length(glm::max(d, glm::vec2(0.0f)));
        float inside = glm::min(glm::max(d.x, d.y), 0.0f);
        return -(inside + outside);
    }

    glm::mat3 buildRotationMatrix(const glm::vec3 &forward, const glm::vec3 &up) const {
        glm::vec3 right = glm::normalize(glm::cross(forward, up));
        glm::vec3 correctedUp = glm::normalize(glm::cross(right, forward));
        return glm::mat3(right, correctedUp, forward);
    }
};

struct SpellEffect {
    enum class Type {
        GRAVITY_WELL,
        CONSTRUCT,
        TELEKINESIS
    };

    Type type;
    glm::vec3 center;
    float radius;
    float strength;
    bool geometryCreated = false;
    int growthStage = 0;      // static constructs grow in steps
    uint64_t targetMaterial;
    glm::vec3 formationColor;
    float formationRadius = 0.0f;
    uint8_t dominantType = 0;

    FormationParams formationParams;

    std::vector<uint64_t> animatedVoxelIDs;

    bool voxelsCleaned = false;
    bool markForRemoval = false;

    VoxelPhysicsBody* physicsBody = nullptr;
    uint64_t physicsBodyId = 0;
    bool isPhysicsEnabled = false;
    uint64_t multicastGroup = 0;
    float launchDelay = 0.0f;
    glm::vec3 initialVelocity = glm::vec3(0.0f);

    bool orbitEnabled = false;
    bool orbitFollowsPlayer = false;
    glm::vec3 orbitAnchor = glm::vec3(0.0f);
    glm::vec3 orbitUp = glm::vec3(0, 1, 0);
    uint64_t orbitEnemyBodyId = 0;

    bool physicsInitialized = false;
    float creationTime = 0.0f;
    float lifetime = 50.0f;
    uint64_t ID;
    PhysicsMeshData physicsMesh;
    DestructibleObject destruct;

    bool  isFragment    = false;
    float splitCooldown = 0.0f;

    struct BurnState {
        bool active = false;
        float t = 0.0f;
        float duration = 1.0f;
        glm::vec3 center = glm::vec3(0.0f);
        float radius = 0.0f;
        float noiseScale = 0.45f;
        float edgeWidth = 0.12f;
        float slowAccum=0.0f;

    };
    BurnState burn;
};

    constexpr uint32_t kAllVoxelTypesMask = 0xFFFFFFFFu;

    inline uint32_t makeVoxelTypeMask(std::initializer_list<uint8_t> types) {
        uint32_t mask = 0u;
        for (uint8_t t : types) if (t < 32) mask |= (1u << t);
        return mask;
    }
struct Chunk;
}
