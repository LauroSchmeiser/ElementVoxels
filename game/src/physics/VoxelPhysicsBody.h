
#pragma once
#include <glm/glm.hpp>
#include "glm/detail/type_quat.hpp"

namespace gl3 {
    struct PhysicsMeshData;
    struct SpellEffect;

    struct VoxelPhysicsBody {
    // Transform
    glm::vec3 position;
    glm::vec3 prevPosition;
    glm::vec3 velocity;
    glm::vec3 angularVelocity;
    glm::quat orientation;

    // Properties
    float mass;
    float radius;
    float restitution = 0.3f;
    float friction = 0.7f;

    // Collision shape (simplified)
    enum class ShapeType { SPHERE, CAPSULE, BOX } shapeType;
    glm::vec3 shapeExtents;

    // Lifecycle
    bool active = true;
    float lifetime = -1.0f;

    // Rendering link
    PhysicsMeshData* renderMesh = nullptr;

    // User data
    void* userData = nullptr;
    SpellEffect* ownerSpell = nullptr;

    uint64_t id = 0;
    uint64_t multicastGroup = 0;

    bool orbitActive = false;
    glm::vec3 orbitAnchor = glm::vec3(0.0f);
    glm::vec3 orbitUp = glm::vec3(0, 1, 0);
    glm::vec3 orbitOffset = glm::vec3(0.0f);

    uint32_t material=0;
    int bodiesCanPassThrough = 0;
    bool stuck = false;
    uint64_t stuckToBodyId = 0;
    glm::vec3 stuckOffset;

    float impactVfxCooldown = 0.0f;
    bool inFluid = false;
};
}