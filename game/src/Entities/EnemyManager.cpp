#include "EnemyManager.h"
#include "EnemyMeshing.h"
#include <stdexcept>
#include <random>
#include "LocalMarchingCubes.h"

namespace gl3 {

    void EnemyManager::init(VoxelPhysicsManager* physics,FixedGridChunkManager* chunkManager, Game* g) {
        physicsMgr = physics;
        chunkMgr=chunkManager;
        game = g;
    }

    EnemyRuntime& EnemyManager::spawn(const EnemyArchetype& type, const glm::vec3& pos) {
        const uint64_t headId = spawnOne(type, pos).inst.id;
        if (!type.isWorm) return *findByEnemyId(headId);

        constexpr int initialSegments = 6;
        const float spacing = type.radius * 1.65f;
        uint64_t previousId = headId;
        for (int i = 1; i < initialSegments; ++i) {
            const glm::vec3 position = pos - glm::vec3(spacing * i, 0.0f, 0.0f);
            const uint64_t id = spawnOne(type, position).inst.id;
            findByEnemyId(previousId)->wormNext = id;
            findByEnemyId(id)->wormPrevious = previousId;
            previousId = id;
        }
        uint64_t id = headId;
        while (EnemyRuntime* segment = findByEnemyId(id)) {
            for (int i = 0; i <= 3; ++i)
                segment->wormTrail.push_back(segment->inst.position - glm::vec3(spacing * i, 0.0f, 0.0f));
            id = segment->wormNext;
        }
        updateWormGroup(headId);
        if (game) {
            EnemyRuntime* head = findByEnemyId(headId);
            const float radius = head->inst.body ? head->inst.body->radius : type.radius + 0.5f;
            head->wormMeat += game->digWormTerrain(
                    pos - glm::vec3(spacing * (initialSegments - 1), 0.0f, 0.0f),
                    pos, radius + 1.5f * VOXEL_SIZE);
        }
        return *findByEnemyId(headId);
    }

    EnemyRuntime& EnemyManager::spawnOne(const EnemyArchetype& type, const glm::vec3& pos) {
        EnemyRuntime e;
        e.inst.id = nextId++;
        e.inst.type = type;
        e.inst.position = pos;
        e.inst.hp = type.maxHP;
        e.inst.baseRadius = type.radius;
        e.inst.currentRadius = type.radius;

        e.volume.init(glm::ivec3(33,33,33), VOXEL_SIZE);

        glm::vec3 centerLocal = glm::vec3(16,16,16) * VOXEL_SIZE;

        // Main body
        int mainMat = 7;
        int mainType = 1;

        if(strcmp(e.inst.type.name, "Burrower") == 0)
        {
            mainMat = 9;
        }
        if(strcmp(e.inst.type.name, "Water") == 0)
        {
            mainType = 3;
        }
        e.volume.unionSphere(centerLocal, type.radius, glm::vec3(0.72f, 0.58f, 0.52f), mainMat, mainType);

        // MUCH bigger front eye bulge
        e.volume.unionSphere(centerLocal + glm::vec3(type.radius * 0.65f, 0, 0),
                             type.radius * 0.65f,  // Larger bulge
                             glm::vec3(0.75f, 0.70f, 0.0f), 8, 1);

        // Small stalk/tendril roots
        glm::vec3 eyeDir = glm::vec3(1.0f, 0.0f, 0.0f);
        int rerollCount=0;

        std::mt19937 rng(std::random_device{}());
        std::uniform_real_distribution<float> distDir(-1.0f, 1.0f);
        for (int i = 0; !type.isWorm && i < 10; ++i) {
            glm::vec3 dir = glm::normalize(glm::vec3(distDir(rng),distDir(rng),distDir(rng)));

            glm::vec3 root = centerLocal + dir * (type.radius * 0.95f);

            if (rerollCount<4&&glm::dot(dir, eyeDir) > 0.3f)
            {
                i--;
                rerollCount++;
                continue;
            }
            const int segments = 8;
            for (int s = 0; s < segments; ++s) {
                float t = float(s) / float(segments - 1);


                float dist = glm::mix(type.radius * 0.20f, type.radius * 1.15f, t);
                float segRadius = glm::mix(type.radius * 0.30f, type.radius * 0.20f, t);

                glm::vec3 segPos = root + dir * dist;
                segPos.y += sin(t * 3.14159f) * type.radius * 0.08f; // subtle curl

                e.volume.unionSphere(
                        segPos,
                        segRadius,
                        glm::vec3(0.36f, 0.22f, 0.26f),
                        mainMat, mainType
                );
            }
        }

        e.inst.meshDirty = true;

        enemies.push_back(std::move(e));
        EnemyRuntime& ref = enemies.back();

        ensurePhysicsBody(ref);
        //rebuildMeshIfNeeded(ref);

        return ref;
    }

    void EnemyManager::ensurePhysicsBody(EnemyRuntime& e) {
        if (!physicsMgr) return;
        if (e.inst.body) return;

        const float r = e.inst.currentRadius;

        e.inst.body = physicsMgr->createBody(
                e.inst.position,
                e.inst.type.mass,
                e.inst.type.shapeType,
                glm::vec3(r+0.5f)
        );

        if (!e.inst.body) return;

        e.inst.bodyId = e.inst.body->id;
        e.inst.body->orientation = e.inst.rotation;
        e.inst.body->velocity = glm::vec3(0);
        e.inst.body->angularVelocity = glm::vec3(0);
        e.inst.body->material=7;


        //e.inst.body->userData = nullptr;
    }


    void EnemyManager::update(float dt, const glm::vec3& playerPos) {
        for (size_t i = 0; i < enemies.size(); /*manual*/) {
            EnemyRuntime& e = enemies[i];

            if (e.inst.type.isWorm) {
                updateWormSegment(e, dt, playerPos);
                rebuildMeshIfNeeded(e);
                size_t totalVerts = 0;
                for (const auto& part : e.renderParts) totalVerts += part.mesh.vertexCount;
                if (e.inst.hp <= 0.0f || totalVerts < 10) {
                    g_SoundManager.playSound(SoundID::Crunch);
                    destroyEnemy(e.inst.bodyId);
                    continue;
                }
                ++i;
                continue;
            }

            glm::vec3 toPlayer = playerPos - e.inst.position;
            float distToPlayer = glm::length(toPlayer);
            glm::vec3 dir = (distToPlayer > 0.001f) ? (toPlayer / distToPlayer) : glm::vec3(1,0,0);

            // reduce only cooldowns for abilities this archetype actually has
            for (size_t s = 0; s < e.inst.cdRemaining.size(); ++s) {
                if (e.inst.type.cooldownsSec[s] > 0.0f) {
                    e.inst.cdRemaining[s] -= dt;
                }
            }

            // update dash timer
            if (e.inst.dashTimeRemaining > 0.0f) {
                e.inst.dashTimeRemaining -= dt;
            }

            if (e.inst.body && e.inst.hp > 0.0f) {
                if(game&&game->getSkillTree().GetPage(1).skills[5].level>0&&Game::sampleTypeAtWorld(chunkMgr,e.inst.position)==3u)
                {
                    e.inst.hp-=2.0f*dt;
                }
                glm::vec3 moveDir = dir;
                float moveSpeed = e.inst.type.moveSpeed;

                // If currently dashing, keep using stored dash direction and boosted speed
                if (e.inst.dashTimeRemaining > 0.0f) {
                    if (glm::length(e.inst.dashDirection) > 0.001f) {
                        moveDir = glm::normalize(e.inst.dashDirection);
                    }
                    moveSpeed *= 7.0f; // dash multiplier
                }

                e.inst.body->velocity = moveDir * moveSpeed + e.pullVelocity;
                e.pullVelocity *= std::exp(-4.0f * glm::max(dt, 0.0f));

                if (glm::length(moveDir) > 0.001f) {
                    glm::quat targetRot = rotateFromTo(glm::vec3(1,0,0), moveDir);
                    e.inst.rotation = glm::slerp(e.inst.rotation, targetRot, 0.08f);
                    e.inst.body->orientation = e.inst.rotation;
                }
            }

            if (e.inst.body) {
                e.inst.position = e.inst.body->position;
            }

            RayCastResult hit = rayCastFromPosition(e.inst.position, dir, 500.0f);

            // Ability slot 0: projectile
            if (e.inst.type.cooldownsSec[0] > 0.0f) {
                float radius = e.inst.type.radius * 1.5f;
                int material = 0;

                if (strcmp(e.inst.type.name, "Boss1") == 0) {
                    radius = 10.0f * VOXEL_SIZE;
                    material = 7.0f;
                } else if(strcmp(e.inst.type.name, "Boss2") == 0)
                {
                    radius = 10.0f * VOXEL_SIZE;
                    material = 9.0f;
                }else if(strcmp(e.inst.type.name, "Consumer") == 0)
                {
                    radius = 6.0f * VOXEL_SIZE;
                    material = 7.0f;
                }

                if (game &&
                    e.inst.cdRemaining[0] <= 0.0f &&
                    glm::distance(hit.hitPosition, playerPos) <= 10 * CHUNK_SIZE * VOXEL_SIZE) {

                    glm::vec3 start = e.inst.position + dir * (e.inst.currentRadius + 1.0f * VOXEL_SIZE);
                    game->spawnEnemyLaunchSphere(
                            start,
                            playerPos,
                            radius,
                            12.0f / glm::sqrt(radius),
                            glm::vec3(1.0f, 0.2f, 0.2f),
                            material
                    );

                    e.inst.cdRemaining[0] = e.inst.type.cooldownsSec[0];
                }
            }

            // Ability slot 1: dash
            if (e.inst.type.cooldownsSec[1] > 0.0f) {
                if (game &&
                    e.inst.cdRemaining[1] <= 0.0f &&
                    distToPlayer <= 10 * CHUNK_SIZE * VOXEL_SIZE) {

                    // dash toward player's last known direction at trigger moment
                    e.inst.dashDirection = dir;
                    e.inst.dashTimeRemaining = 1.0f; // short burst duration
                    e.inst.cdRemaining[1] = e.inst.type.cooldownsSec[1];
                }
            }

            rebuildMeshIfNeeded(e);

            const uint32_t kTooSmallVtx = 10;
            size_t totalVerts = 0;
            for (const auto& part : e.renderParts) {
                totalVerts += part.mesh.vertexCount;
            }

            if (e.inst.hp <= 0.0f || totalVerts < kTooSmallVtx) {
                g_SoundManager.playSound(SoundID::Crunch);
                game->convertWorldToMaterial(e.inst.position,e.inst.baseRadius*1.5f,7);
                destroyEnemy(e.inst.bodyId);
                continue;
            }

            ++i;
        }
        growWorms();
    }

    EnemyRuntime* EnemyManager::findByEnemyId(uint64_t id) {
        if (id == 0) return nullptr;
        for (auto& e : enemies) {
            if (e.inst.id == id) return &e;
        }
        return nullptr;
    }

    bool EnemyManager::countsAsEnemy(const EnemyRuntime& e) const {
        if (e.inst.hp <= 0.0f || e.inst.pendingRemoval) return false;
        if (!e.inst.type.isWorm || e.wormPrevious == 0) return true;
        for (const auto& previous : enemies) {
            if (previous.inst.id == e.wormPrevious)
                return previous.inst.hp <= 0.0f || previous.inst.pendingRemoval;
        }
        return true;
    }

    void EnemyManager::updateWormGroup(uint64_t headId) {
        uint64_t id = headId;
        while (EnemyRuntime* e = findByEnemyId(id)) {
            if (e->inst.body) e->inst.body->wormGroup = headId;
            id = e->wormNext;
        }
    }

    void EnemyManager::onWormStep(VoxelPhysicsBody* body, const glm::vec3& from, const glm::vec3& to) {
        if (!body || !game) return;
        EnemyRuntime* e = findByBodyId(body->id);
        if (!e || !e->inst.type.isWorm || e->wormPrevious != 0 || e->inst.hp <= 0.0f) return;
        e->wormMeat += game->digWormTerrain(from, to, body->radius + 1.5f * VOXEL_SIZE);
    }

    void EnemyManager::updateWormSegment(EnemyRuntime& e, float dt, const glm::vec3& playerPos) {
        if (!e.inst.body) {
            e.inst.hp = 0.0f;
            return;
        }
        e.inst.position = e.inst.body->position;
        if (dt <= 0.0f || e.inst.hp <= 0.0f) return;
        if (game && game->getSkillTree().GetPage(1).skills[5].level > 0 &&
            Game::sampleTypeAtWorld(chunkMgr, e.inst.position) == 3u)
            e.inst.hp -= 2.0f * dt;

        const float spacing = e.inst.type.radius * 1.65f;
        if (e.wormTrail.empty() ||
            glm::distance(e.wormTrail.front(), e.inst.position) >= 0.5f * VOXEL_SIZE)
            e.wormTrail.push_front(e.inst.position);
        float trailLength = 0.0f;
        for (size_t i = 1; i < e.wormTrail.size(); ++i) {
            trailLength += glm::distance(e.wormTrail[i - 1], e.wormTrail[i]);
            if (trailLength > spacing * 3.0f) {
                e.wormTrail.erase(e.wormTrail.begin() + i + 1, e.wormTrail.end());
                break;
            }
        }

        glm::vec3 direction = e.wormHeading;
        if (e.wormPrevious == 0) {
            const glm::vec3 target = playerPos - e.inst.position;
            if (glm::length(target) > 0.001f) {
                const glm::vec3 desired = glm::normalize(target);
                const float angle = std::acos(glm::clamp(glm::dot(direction, desired), -1.0f, 1.0f));
                if (angle > 0.0001f) {
                    constexpr float turnRate = 0.55f;
                    const glm::quat turn = rotateFromTo(direction, desired);
                    direction = glm::normalize(glm::slerp(glm::quat(1, 0, 0, 0), turn,
                                                          glm::min(1.0f, turnRate * dt / angle)) * direction);
                }
            }
            e.inst.body->velocity = direction * e.inst.type.moveSpeed + e.pullVelocity;
        } else if (EnemyRuntime* previous = findByEnemyId(e.wormPrevious)) {
            glm::vec3 target = previous->inst.body
                               ? previous->inst.body->position : previous->inst.position;
            float remaining = spacing;
            for (const glm::vec3& point : previous->wormTrail) {
                const glm::vec3 segment = point - target;
                const float length = glm::length(segment);
                if (length >= remaining && length > 0.001f) {
                    target += segment * (remaining / length);
                    remaining = 0.0f;
                    break;
                }
                target = point;
                remaining -= length;
            }
            const glm::vec3 delta = target - e.inst.position;
            const float distance = glm::length(delta);
            if (distance > 0.001f) direction = delta / distance;
            const float speed = glm::clamp(distance * 4.0f,
                                           0.0f, e.inst.type.moveSpeed * 2.0f);
            e.inst.body->velocity = direction * speed + e.pullVelocity;
        }
        e.pullVelocity *= std::exp(-4.0f * dt);
        e.wormHeading = direction;
        e.inst.rotation = rotateFromTo(glm::vec3(1, 0, 0), direction);
        e.inst.body->orientation = e.inst.rotation;
        e.inst.body->angularVelocity = glm::vec3(0.0f);
    }

    void EnemyManager::growWorms() {
        constexpr uint64_t meatPerSegment = 100;
        constexpr size_t maxSegments = 24;
        std::vector<uint64_t> heads;
        for (const auto& e : enemies) {
            if (e.inst.type.isWorm && e.wormPrevious == 0 && e.inst.hp > 0.0f)
                heads.push_back(e.inst.id);
        }
        for (uint64_t headId : heads) {
            EnemyRuntime* head = findByEnemyId(headId);
            if (!head) continue;
            uint64_t tailId = headId;
            size_t count = 1;
            while (EnemyRuntime* tail = findByEnemyId(tailId)) {
                if (tail->wormNext == 0) break;
                tailId = tail->wormNext;
                ++count;
            }
            while (count < maxSegments && head->wormMeat >= meatPerSegment) {
                EnemyRuntime* tail = findByEnemyId(tailId);
                if (!tail) break;
                const EnemyArchetype type = tail->inst.type;
                const glm::vec3 heading = tail->wormHeading;
                const glm::vec3 position = tail->inst.body ? tail->inst.body->position : tail->inst.position;
                const uint64_t id = spawnOne(type, position).inst.id;
                tail = findByEnemyId(tailId);
                head = findByEnemyId(headId);
                EnemyRuntime* added = findByEnemyId(id);
                tail->wormNext = id;
                added->wormPrevious = tailId;
                added->wormHeading = heading;
                if (added->inst.body) added->inst.body->wormGroup = headId;
                head->wormMeat -= meatPerSegment;
                tailId = id;
                ++count;
            }
        }
    }

    glm::quat EnemyManager::rotateFromTo(const glm::vec3& from, const glm::vec3& to)
    {
        glm::vec3 f = glm::normalize(from);
        glm::vec3 t = glm::normalize(to);

        float cosTheta = glm::dot(f, t);

        if (cosTheta > 0.9999f) return glm::quat(1,0,0,0);

        if (cosTheta < -0.9999f) {
            glm::vec3 axis = glm::cross(glm::vec3(0,1,0), f);
            if (glm::length(axis) < 1e-4f)
                axis = glm::cross(glm::vec3(0,0,1), f);
            axis = glm::normalize(axis);
            return glm::angleAxis(glm::pi<float>(), axis);
        }

        glm::vec3 axis = glm::normalize(glm::cross(f, t));
        float angle = acos(glm::clamp(cosTheta, -1.0f, 1.0f));
        return glm::angleAxis(angle, axis);
    }

    void EnemyManager::applyDamageSphere(uint64_t enemyId,
                                         const glm::vec3& hitWorldPos,
                                         float radiusWorld,
                                         float carveStrength,
                                         float healthDamage)
    {
        EnemyRuntime* e = findByBodyId(enemyId);
        if (!e) return;

        const glm::vec3 origin = e->inst.type.isWorm && e->inst.body
                                 ? e->inst.body->position : e->inst.position;
        glm::vec3 hitLocal = hitWorldPos - origin;
        if (e->inst.type.isWorm) {
            const glm::quat rotation = e->inst.body ? e->inst.body->orientation : e->inst.rotation;
            hitLocal = glm::inverse(rotation) * hitLocal;
        }
        glm::vec3 volumeCenterLocal = glm::vec3(16, 16, 16) * VOXEL_SIZE;
        glm::vec3 carveCenter = hitLocal + volumeCenterLocal;

        e->volume.carveSphere(carveCenter, radiusWorld, carveStrength);
        e->inst.hp -= healthDamage;
        e->inst.meshDirty = true;

        g_SoundManager.playSound(SoundID::MeatStick);
    }

    EnemyRuntime* EnemyManager::findByBodyId(uint64_t bodyId) {
        for (auto& e : enemies) {
            if (e.inst.bodyId == bodyId) return &e;
        }
        return nullptr;
    }

    const EnemyRuntime* EnemyManager::findByBodyId(uint64_t bodyId) const {
        for (const auto& e : enemies) {
            if (e.inst.bodyId == bodyId) return &e;
        }
        return nullptr;
    }

    void EnemyManager::destroyRenderMesh(PhysicsMeshData& mesh) {
        if (mesh.vao) {
            glDeleteVertexArrays(1, &mesh.vao);
            mesh.vao = 0;
        }
        if (mesh.vbo) {
            glDeleteBuffers(1, &mesh.vbo);
            mesh.vbo = 0;
        }
        mesh.isValid = false;
        mesh.vertexCount = 0;
    }

    void EnemyManager::rebuildMeshIfNeeded(EnemyRuntime& e) {
        if (!e.inst.meshDirty) return;
        if (!game) return;

        for (auto& part : e.renderParts) {
            destroyRenderMesh(part.mesh);
        }
        e.renderParts.clear();

        gl3::LocalMesh mesh = gl3::buildMeshLocalMC(e.volume);

        e.renderParts.reserve(mesh.parts.size());

        for (const auto& src : mesh.parts) {
            EnemyRenderPart part;
            part.material = src.material;

            game->createPhysicsMeshData(
                    part.mesh,
                    src.vertices,
                    src.normals,
                    src.colors,
                    src.uvs,
                    src.flags
            );

            e.renderParts.push_back(std::move(part));
        }

        e.inst.meshDirty = false;
    }

    void EnemyManager::destroyEnemy(uint64_t bodyId) {
        auto it = std::find_if(
                enemies.begin(),
                enemies.end(),
                [bodyId](const EnemyRuntime& enemy) {
                    return enemy.inst.bodyId == bodyId;
                }
        );

        if (it == enemies.end()) {
            return;
        }

        EnemyRuntime& enemy = *it;

        if (enemy.inst.type.isWorm) {
            const uint64_t previousId = enemy.wormPrevious;
            const uint64_t nextId = enemy.wormNext;
            if (EnemyRuntime* previous = findByEnemyId(previousId)) previous->wormNext = 0;
            if (EnemyRuntime* next = findByEnemyId(nextId)) {
                next->wormPrevious = 0;
                next->wormMeat = previousId == 0 ? enemy.wormMeat : 0;
                updateWormGroup(nextId);
            }
        }

        std::cout << "destroy Enemy\n";

        if (physicsMgr && enemy.inst.bodyId != 0) {
            physicsMgr->removeBody(enemy.inst.bodyId);
            enemy.inst.bodyId = 0;
            enemy.inst.body = nullptr;
        }

        for (auto& part : enemy.renderParts) {
            destroyRenderMesh(part.mesh);
        }

        if (it != enemies.end() - 1) {
            *it = std::move(enemies.back());
        }

        enemies.pop_back();
    }

    RayCastResult EnemyManager::rayCastFromPosition(glm::vec3 position, glm::vec3 direction, float maxDistance) {
        RayCastResult result;
        result.hit = false;

        glm::vec3 rayDir = direction;
        glm::vec3 rayOrigin = position;

        float stepSize = 0.25f;
        float currentDist = 0.0f;

        while (currentDist < maxDistance) {
            glm::vec3 samplePos = rayOrigin + rayDir * currentDist;

            ChunkCoord coord;
            coord.x = chunkMgr->worldToChunk(samplePos.x);
            coord.y = chunkMgr->worldToChunk(samplePos.y);
            coord.z = chunkMgr->worldToChunk(samplePos.z);

            Chunk* chunk = chunkMgr->getChunk(coord);
            if (chunk&&!chunk->isCleared&&chunk->voxelData) {
                glm::vec3 chunkMin = chunkMgr->getChunkMin(coord);
                glm::ivec3 localPos = glm::ivec3(
                        samplePos.x - chunkMin.x,
                        samplePos.y - chunkMin.y,
                        samplePos.z - chunkMin.z
                );

                if (localPos.x >= 0 && localPos.x <= CHUNK_SIZE &&
                    localPos.y >= 0 && localPos.y <= CHUNK_SIZE &&
                    localPos.z >= 0 && localPos.z <= CHUNK_SIZE) {

                    if (chunk->voxels(localPos.x,localPos.y,localPos.z).isSolid()) {
                        result.hitPosition = samplePos;
                        result.hitNormal = chunkMgr->calculateNormalAt(chunk, localPos);
                        result.distance = currentDist;
                        result.hit = true;
                        return result;
                    }
                }
            }

            currentDist += stepSize;
        }

        result.hitPosition = rayOrigin + rayDir * maxDistance;
        result.hitNormal = -rayDir;
        result.distance = maxDistance;
        result.hit = false;
        return result;
    }

}