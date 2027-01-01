
#pragma once
#include <glm/glm.hpp>
#include "glm/detail/type_quat.hpp"
#include <memory>
#include <functional>

namespace gl3 {
    struct PhysicsMeshData;
    struct SpellEffect;
    struct SpellPayload;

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
    uint64_t wormGroup = 0;
    uint64_t multicastGroup = 0;
    float groupCollisionGrace = 0.0f;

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

    bool fluid = false;
    bool fluidSlowed = false;

    bool useAxisProbes = false;
    glm::vec3 probeAxis = glm::vec3(0, 0, 1);
    float probeLength = 0.0f;
    float probeRadius = 0.0f;
    float penetrationEnergy = 0.0f;
    bool sharpContact = false;
    bool pierceStarted = false;   // first step also cuts from the body centre to the tip
    // Trigger state. payload == nullptr means nothing to trigger.
    std::shared_ptr<const SpellPayload> payload;
    float triggerAge = 0.0f;
    float contactCooldown = 0.0f;
    int contactCount = 0;
    bool contactPending = false;
    bool tipInSolid = false;
    glm::vec3 contactPoint = glm::vec3(0.0f);
    glm::vec3 contactNormal = glm::vec3(0.0f);
    glm::vec3 contactVelocity = glm::vec3(0.0f);
    uint32_t contactMaterial = 0xFFFFFFFFu;
    // SpellAnchor: immovable carrier for a static construct's trigger.
    // Ignores terrain, players and enemies; only spell projectiles touch it.
    bool isAnchor = false;
    float anchorExtent = 0.0f;                                    // construct bounding radius
    std::function<bool(const glm::vec3&, float)> anchorHitTest;   // (point, reach) against the construct
    uint64_t lastAnchorHit = 0;                                   // one hit per projectile and anchor
    bool shattered = false;       // physics removes the body, no voxels left behind
};
}