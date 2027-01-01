#pragma once
#include <vector>
#include <memory>
#include <deque>

#include "Enemy.h"
#include "EnemyVoxelVolume.h"
#include "../Game.h"

namespace gl3 {

    using EnemyDamageCallback = std::function<void(
            VoxelPhysicsBody* body,
            float damage
    )>;

    struct PhysicsMeshData;

    struct EnemyRenderPart {
        uint32_t material = 0;
        PhysicsMeshData mesh;
    };

    struct EnemyRuntime {
        EnemyInstance inst;
        gl3::LocalVoxelVolume volume;
        std::vector<EnemyRenderPart> renderParts;
        glm::vec3 pullVelocity{0.0f};
        uint64_t wormPrevious = 0;
        uint64_t wormNext = 0;
        uint64_t wormMeat = 0;
        glm::vec3 wormHeading{1.0f, 0.0f, 0.0f};
        std::deque<glm::vec3> wormTrail;
    };

    struct RayCastResult {
        glm::vec3 hitPosition;
        glm::vec3 hitNormal;
        float distance;
        bool hit;
    };

    class VoxelPhysicsManager;

    class EnemyManager {
    public:
        void init(VoxelPhysicsManager* physics,FixedGridChunkManager* chunkManager, Game* game);
        EnemyRuntime& spawn(const EnemyArchetype& type, const glm::vec3& pos);

        void update(float dt, const glm::vec3& playerPos);
        void onWormStep(VoxelPhysicsBody* body, const glm::vec3& from, const glm::vec3& to);
        bool countsAsEnemy(const EnemyRuntime& e) const;

        // damage API
        void applyDamageSphere(uint64_t enemyId,
                               const glm::vec3& hitWorldPos,
                               float radiusWorld,
                               float carveStrength,
                               float healthDamage);

        std::vector<EnemyRuntime>& all() { return enemies; }

        void destroyEnemy(uint64_t bodyId);

        uint32_t getEnemiesAlive() const { return (uint32_t)enemies.size(); }

        glm::vec3 getEnemyPos(size_t idx) const { return enemies.at(idx).inst.position; }

        float getEnemyHP(size_t idx) const { return enemies.at(idx).inst.hp; }
        void setEnemyHP(size_t idx, float hp) { enemies.at(idx).inst.hp = hp; }

        float getEnemyMat(size_t idx) const {
            const EnemyRuntime& enemy = enemies.at(idx);
            return enemy.inst.body ? enemy.inst.body->material : 0.0f;
        }
        void setEnemyMat(size_t idx, int mat) {
            EnemyRuntime& enemy = enemies.at(idx);
            if (enemy.inst.body) enemy.inst.body->material = mat;
        }

        float getEnemyRadius(size_t idx) const {
            const EnemyRuntime& enemy = enemies.at(idx);
            return enemy.inst.body ? enemy.inst.body->radius : enemy.inst.currentRadius;
        }
        void setEnemyRadius(size_t idx, float r)
        {
            EnemyRuntime& enemy = enemies.at(idx);
            if (enemy.inst.body) {
                enemy.inst.body->radius = r;
            }
            enemy.inst.currentRadius = r;
            enemy.inst.meshDirty = true;
            rebuildMeshIfNeeded(enemy);
        }

        EnemyRuntime* findByBodyId(uint64_t bodyId);
        const EnemyRuntime* findByBodyId(uint64_t bodyId) const;

        void setEnemyDamageCallback(EnemyDamageCallback cb) { enemyDamageCallback = cb; }


    private:
        Game* game = nullptr;
        void ensurePhysicsBody(EnemyRuntime& e);
        EnemyRuntime& spawnOne(const EnemyArchetype& type, const glm::vec3& pos);
        EnemyRuntime* findByEnemyId(uint64_t id);
        void updateWormSegment(EnemyRuntime& e, float dt, const glm::vec3& playerPos);
        void growWorms();
        void updateWormGroup(uint64_t headId);
        void rebuildMeshIfNeeded(EnemyRuntime& e);
        RayCastResult rayCastFromPosition(glm::vec3 position,  glm::vec3 direction, float maxDistance = 1000.0f);

        VoxelPhysicsManager* physicsMgr = nullptr;
        FixedGridChunkManager* chunkMgr = nullptr;
        std::vector<EnemyRuntime> enemies;
        uint64_t nextId = 1;

        void destroyRenderMesh(PhysicsMeshData &mesh);

        glm::quat rotateFromTo(const glm::vec3 &from, const glm::vec3 &to);

        EnemyDamageCallback enemyDamageCallback;

    };

}