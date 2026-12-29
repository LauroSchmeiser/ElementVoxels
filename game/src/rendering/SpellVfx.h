#pragma once
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>
#include <glad/glad.h>
#include <glm/glm.hpp>

namespace gl3 {

    // Trigger blasts and spell anchors. Self-contained: own shader and meshes.
    class SpellVfx {
    public:
        struct Anchor { glm::vec3 position; glm::vec3 color; float size; };

        void spawn(const glm::vec3& position, float radius, const glm::vec3& color, float now) {
            blasts_.push_back({position, color, radius, now});
        }

        void render(const glm::mat4& viewProj, const glm::vec3& camera, float now,
                    const std::vector<Anchor>& anchors) {
            blasts_.erase(std::remove_if(blasts_.begin(), blasts_.end(), [now](const Blast& b) {
                return now - b.start > kDuration || now < b.start;
            }), blasts_.end());
            if (blasts_.empty() && anchors.empty()) return;
            init();

            const GLboolean blend = glIsEnabled(GL_BLEND);
            const GLboolean cull = glIsEnabled(GL_CULL_FACE);
            const GLboolean depth = glIsEnabled(GL_DEPTH_TEST);
            GLint src = 0, dst = 0;
            glGetIntegerv(GL_BLEND_SRC_RGB, &src);
            glGetIntegerv(GL_BLEND_DST_RGB, &dst);

            glEnable(GL_BLEND);
            glDisable(GL_CULL_FACE);
            glDepthMask(GL_FALSE);
            glUseProgram(program_);
            glUniformMatrix4fv(glGetUniformLocation(program_, "viewProj"), 1, GL_FALSE, &viewProj[0][0]);
            glUniform3f(glGetUniformLocation(program_, "camera"), camera.x, camera.y, camera.z);

            // Blasts: a shell that grows to the exact effect radius, then fades
            glBlendFunc(GL_SRC_ALPHA, GL_ONE);
            glBindVertexArray(sphere_.vao);
            for (const Blast& b : blasts_) {
                const float t = (now - b.start) / kDuration;
                const float grow = 1.0f - std::pow(1.0f - std::min(t * 2.0f, 1.0f), 3.0f);
                const float fade = 1.0f - t;
                draw(b.position, b.radius * grow, 0.0f, b.color, fade, 1.0f, t, sphere_.count);
                // white-hot flash at the start
                if (t < 0.25f) {
                    draw(b.position, b.radius * 0.45f * grow, 0.0f, glm::vec3(1.0f, 0.95f, 0.8f),
                         1.0f - t * 4.0f, 0.0f, t, sphere_.count);
                }
            }

            // Anchors: spinning crystal with a ring. The faint pass shows through the construct.
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            for (const Anchor& a : anchors) {
                const float pulse = 1.0f + 0.12f * std::sin(now * 4.0f);
                for (int pass = 0; pass < 2; ++pass) {
                    if (pass == 0) glDisable(GL_DEPTH_TEST); else glEnable(GL_DEPTH_TEST);
                    const float alpha = pass == 0 ? 0.35f : 0.95f;
                    glBindVertexArray(crystal_.vao);
                    draw(a.position, a.size * pulse, now * 1.5f, a.color, alpha, 0.0f, 0.0f, crystal_.count);
                    glBindVertexArray(ring_.vao);
                    draw(a.position, a.size * 1.8f, -now, a.color, alpha, 0.0f, 0.0f, ring_.count);
                }
            }

            glBindVertexArray(0);
            glDepthMask(GL_TRUE);
            glBlendFunc(static_cast<GLenum>(src), static_cast<GLenum>(dst));
            if (!blend) glDisable(GL_BLEND);
            if (cull) glEnable(GL_CULL_FACE);
            if (depth) glEnable(GL_DEPTH_TEST); else glDisable(GL_DEPTH_TEST);
        }

    private:
        static constexpr float kDuration = 0.8f;
        struct Blast { glm::vec3 position, color; float radius, start; };
        struct Mesh { GLuint vao = 0, vbo = 0; GLsizei count = 0; };

        std::vector<Blast> blasts_;
        Mesh sphere_, crystal_, ring_;
        GLuint program_ = 0;

        void draw(const glm::vec3& centre, float scale, float spin, const glm::vec3& color,
                  float alpha, float shell, float age, GLsizei count) const {
            glUniform3f(glGetUniformLocation(program_, "centre"), centre.x, centre.y, centre.z);
            glUniform1f(glGetUniformLocation(program_, "scale"), scale);
            glUniform1f(glGetUniformLocation(program_, "spin"), spin);
            glUniform4f(glGetUniformLocation(program_, "color"), color.r, color.g, color.b, alpha);
            glUniform1f(glGetUniformLocation(program_, "shell"), shell);
            glUniform1f(glGetUniformLocation(program_, "age"), age);
            glDrawArrays(GL_TRIANGLES, 0, count);
        }

        static Mesh upload(const std::vector<glm::vec3>& v) {
            Mesh m;
            m.count = static_cast<GLsizei>(v.size());
            glGenVertexArrays(1, &m.vao);
            glGenBuffers(1, &m.vbo);
            glBindVertexArray(m.vao);
            glBindBuffer(GL_ARRAY_BUFFER, m.vbo);
            glBufferData(GL_ARRAY_BUFFER, v.size() * sizeof(glm::vec3), v.data(), GL_STATIC_DRAW);
            glEnableVertexAttribArray(0);
            glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(glm::vec3), nullptr);
            glBindVertexArray(0);
            return m;
        }

        void init() {
            if (program_) return;

            // unit sphere
            std::vector<glm::vec3> v;
            const int stacks = 20, slices = 32;
            const float pi = 3.14159265f;
            const auto point = [&](int i, int j) {
                const float a = pi * i / stacks, b = 2.0f * pi * j / slices;
                return glm::vec3(std::sin(a) * std::cos(b), std::cos(a), std::sin(a) * std::sin(b));
            };
            for (int i = 0; i < stacks; ++i)
                for (int j = 0; j < slices; ++j)
                    for (const glm::vec3& p : {point(i, j), point(i + 1, j), point(i + 1, j + 1),
                                               point(i, j), point(i + 1, j + 1), point(i, j + 1)})
                        v.push_back(p);
            sphere_ = upload(v);

            // crystal (stretched octahedron)
            v.clear();
            const glm::vec3 eq[4] = {{0.7f, 0, 0}, {0, 0, 0.7f}, {-0.7f, 0, 0}, {0, 0, -0.7f}};
            for (int i = 0; i < 4; ++i)
                for (float y : {1.3f, -1.3f})
                    for (const glm::vec3& p : {eq[i], eq[(i + 1) % 4], glm::vec3(0, y, 0)})
                        v.push_back(p);
            crystal_ = upload(v);

            // flat ring
            v.clear();
            for (int j = 0; j < 32; ++j) {
                const float a = 2.0f * pi * j / 32, b = 2.0f * pi * (j + 1) / 32;
                const glm::vec3 p(std::cos(a), 0, std::sin(a)), q(std::cos(b), 0, std::sin(b));
                for (const glm::vec3& c : {p * 0.85f, p, q, p * 0.85f, q, q * 0.85f}) v.push_back(c);
            }
            ring_ = upload(v);

            const char* vs = R"(#version 330 core
                layout(location = 0) in vec3 aPos;
                uniform mat4 viewProj;
                uniform vec3 centre;
                uniform float scale, spin;
                out vec3 world;
                out vec3 local;
                void main() {
                    float c = cos(spin), s = sin(spin);
                    vec3 p = vec3(c * aPos.x - s * aPos.z, aPos.y, s * aPos.x + c * aPos.z);
                    local = aPos;
                    world = centre + p * scale;
                    gl_Position = viewProj * vec4(world, 1.0);
                })";
            const char* fs = R"(#version 330 core
                in vec3 world;
                in vec3 local;
                uniform vec3 camera, centre;
                uniform vec4 color;
                uniform float shell, age;
                out vec4 fragColor;
                void main() {
                    if (shell > 0.5) {
                        // bright rim plus moving energy bands
                        vec3 n = normalize(world - centre);
                        float rim = pow(1.0 - abs(dot(n, normalize(camera - world))), 2.0);
                        float band = sin(local.x * 9.0 + age * 20.0) * sin(local.y * 11.0 - age * 14.0)
                                   * sin(local.z * 10.0 + age * 17.0);
                        float a = 0.18 + 0.8 * rim + 0.5 * smoothstep(0.15, 0.6, band);
                        fragColor = vec4(color.rgb * (1.0 + rim), a * color.a);
                    } else {
                        // flat facets so the crystal reads as solid
                        vec3 n = normalize(cross(dFdx(world), dFdy(world)));
                        float light = 0.55 + 0.45 * abs(dot(n, normalize(vec3(0.4, 0.8, 0.45))));
                        fragColor = vec4(color.rgb * light * 1.3, color.a);
                    }
                })";
            const auto compile = [](GLenum type, const char* source) {
                const GLuint shader = glCreateShader(type);
                glShaderSource(shader, 1, &source, nullptr);
                glCompileShader(shader);
                GLint ok = 0;
                glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
                if (!ok) std::cerr << "SpellVfx shader failed to compile\n";
                return shader;
            };
            const GLuint vert = compile(GL_VERTEX_SHADER, vs);
            const GLuint frag = compile(GL_FRAGMENT_SHADER, fs);
            program_ = glCreateProgram();
            glAttachShader(program_, vert);
            glAttachShader(program_, frag);
            glLinkProgram(program_);
            glDeleteShader(vert);
            glDeleteShader(frag);
        }
    };
}
