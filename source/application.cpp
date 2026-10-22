#include "application.hpp"
#include "math.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>

#include <imgui.h>

extern "C" {
#include "torus.h"
}

namespace application {

    namespace {

        const auto& context = graphics::internal::context;

        using lab_math::Mat4;
        using lab_math::Vec3;

        const uint32_t max_point_lights = 64;
        const uint32_t max_spot_lights = 64;

        enum class ProjectionType {
            Perspective = 0,
            Orthographic = 1,
        };

        struct SceneUniforms {
            float viewProjection[16];
            alignas(16) float cameraPosition[3];
            alignas(16) float directionalDirection[3];
            alignas(16) float directionalColor[3];
            alignas(16) float ambientLight[3];
            uint32_t pointLightCount;
            uint32_t spotLightCount;
            float vertexColorStrength;
        };

        struct ObjectUniforms {
            float model[16];
            alignas(16) float albedo[3];
            alignas(16) float specular[3];
            float shininess;
        };

        struct GpuPointLight {
            float position[3];
            float intensity;
            float color[3];
            float _padding;
        };

        struct GpuSpotLight {
            float position[3];
            float intensity;
            float color[3];
            float cosInner;
            float direction[3];
            float cosOuter;
        };

        struct GpuBuffer {
            VkBuffer buffer = nullptr;
            VmaAllocation allocation = nullptr;
            void* mapped = nullptr;
            size_t size = 0;
        };

        struct PointLight {
            Vec3 position{};
            float color[3] = { 1.0f, 1.0f, 1.0f };
            float intensity = 10.0f;
        };

        struct SpotLight {
            Vec3 position{};
            float yawDegrees = 0.0f;
            float pitchDegrees = -90.0f;
            float color[3] = { 1.0f, 1.0f, 1.0f };
            float intensity = 20.0f;
            float innerAngleDegrees = 20.0f;
            float outerAngleDegrees = 35.0f;
        };

        GpuBuffer vertexBuffer;
        GpuBuffer indexBuffer;
        uint32_t indexCount = 0;

        GpuBuffer sceneUniformBuffer;
        GpuBuffer pointLightBuffer;
        GpuBuffer spotLightBuffer;
        GpuBuffer objectUniformBuffer;

        VkDescriptorSetLayout sceneDescriptorSetLayout = nullptr;
        VkDescriptorSetLayout objectDescriptorSetLayout = nullptr;
        VkDescriptorPool descriptorPool = nullptr;
        VkDescriptorSet sceneDescriptorSet = nullptr;
        VkDescriptorSet objectDescriptorSet = nullptr;

        VkPipelineLayout pipelineLayout = nullptr;
        VkPipeline pipeline = nullptr;
        VkShaderModule vertexShader = nullptr;
        VkShaderModule fragmentShader = nullptr;

        Vec3 objectPosition{ 0.0f, 0.0f, 6.5f };
        Vec3 objectRotationDegrees{ 60.0f, 20.0f, 0.0f };
        Vec3 objectScale{ 1.0f, 1.0f, 1.0f };

        float albedo[3] = { 1.0f, 0.8f, 0.7f };
        float specularColor[3] = { 0.5f, 0.5f, 0.5f };
        float shininess = 32.0f;
        float vertexColorStrength = 1.0f;

        ProjectionType projectionType = ProjectionType::Perspective;
        float orthographicHeight = 8.5f;
        float perspectiveFovDegrees = 55.0f;
        float nearPlane = 0.1f;
        float farPlane = 60.0f;

        const Vec3 defaultCameraPosition{ 0.0f, 0.0f, -3.0f };

        Vec3 cameraPosition = defaultCameraPosition;
        float cameraYawDegrees = 0.0f;
        float cameraPitchDegrees = 0.0f;
        float cameraRollDegrees = 0.0f;
        float cameraMoveStep = 0.25f;

        float ambientColor[3] = { 1.0f, 1.0f, 1.0f };
        float ambientIntensity = 0.08f;

        bool directionalEnabled = true;
        float directionalColor[3] = { 1.0f, 1.0f, 1.0f };
        float directionalIntensity = 0.6f;
        float directionalYawDegrees = 0.0f;
        float directionalPitchDegrees = -45.0f;

        std::vector<PointLight> pointLights;
        std::vector<SpotLight> spotLights;

        const Vec3 sceneCenter{ 0.0f, 0.0f, 6.5f };

        double previousWallTime = 0.0;
        double animationTime = 0.0;

        bool animationPlaying = true;
        bool animateObject = true;
        bool resetAnimationRequested = false;
        float animationSpeed = 1.0f;
        float trajectoryRadius = 1.0f;
        float trajectoryVerticalAmplitude = 0.8f;
        float trajectoryDepthAmplitude = 0.7f;
        float trajectoryVerticalFrequency = 2.0f;
        float trajectoryDepthFrequency = 0.5f;
        Vec3 animatedRotationSpeedDegrees{ 20.0f, 30.0f, 40.0f };

        bool createHostBuffer(size_t size, VkBufferUsageFlags usage, GpuBuffer& result) {
            const VkBufferCreateInfo bufferInfo = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = size,
                .usage = usage,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            };

            const VmaAllocationCreateInfo allocationInfo = {
                .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
                         VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
                .usage = VMA_MEMORY_USAGE_AUTO,
            };

            VmaAllocationInfo info{};

            if (vmaCreateBuffer(context.allocator, &bufferInfo, &allocationInfo,
                &result.buffer, &result.allocation, &info) != VK_SUCCESS) {
                std::cerr << "Failed to create Vulkan buffer\n";
                return false;
            }

            result.mapped = info.pMappedData;
            result.size = size;
            return true;
        }

        void writeBuffer(GpuBuffer& buffer, const void* data, size_t size) {
            std::memcpy(buffer.mapped, data, size);
            vmaFlushAllocation(context.allocator, buffer.allocation, 0, size);
        }

        void destroyBuffer(GpuBuffer& buffer) {
            if (buffer.buffer != nullptr) {
                vmaDestroyBuffer(context.allocator, buffer.buffer, buffer.allocation);
                buffer.buffer = nullptr;
                buffer.allocation = nullptr;
                buffer.mapped = nullptr;
            }
        }

        bool loadShaderModule(const char* name, VkShaderModule& shaderModule) {
            const std::string path = std::string(SHADER_DIR) + "/" + name;

            std::ifstream file(path, std::ios::binary | std::ios::ate);
            if (!file) {
                std::cerr << "Failed to open shader: " << path << '\n';
                return false;
            }

            const std::streamsize fileSize = file.tellg();
            std::vector<uint32_t> code(static_cast<size_t>(fileSize) / sizeof(uint32_t));

            file.seekg(0);
            file.read(reinterpret_cast<char*>(code.data()), fileSize);

            const VkShaderModuleCreateInfo shaderInfo = {
                .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                .codeSize = static_cast<size_t>(fileSize),
                .pCode = code.data(),
            };

            if (vkCreateShaderModule(context.device, &shaderInfo, nullptr, &shaderModule) != VK_SUCCESS) {
                std::cerr << "Failed to create shader module: " << path << '\n';
                return false;
            }
            return true;
        }

        bool createMesh() {
            TorusMesh mesh = torus_create(1.5f, 0.5f, 64, 32);
            if (mesh.vertices == nullptr || mesh.indices == nullptr) {
                std::cerr << "Failed to create torus geometry\n";
                return false;
            }

            indexCount = mesh.index_count;

            const size_t vertexSize = sizeof(TorusVertex) * mesh.vertex_count;
            const size_t indexSize = sizeof(unsigned int) * mesh.index_count;

            const bool ok =
                createHostBuffer(vertexSize, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertexBuffer) &&
                createHostBuffer(indexSize, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indexBuffer);

            if (ok) {
                writeBuffer(vertexBuffer, mesh.vertices, vertexSize);
                writeBuffer(indexBuffer, mesh.indices, indexSize);
            }

            torus_destroy(&mesh);
            return ok;
        }

        bool createDescriptors() {
            const VkShaderStageFlags bothStages =
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

            const VkDescriptorSetLayoutBinding sceneBindings[3] = {
                {
                    .binding = 0,
                    .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                    .descriptorCount = 1,
                    .stageFlags = bothStages,
                },
                {
                    .binding = 1,
                    .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    .descriptorCount = 1,
                    .stageFlags = bothStages,
                },
                {
                    .binding = 2,
                    .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    .descriptorCount = 1,
                    .stageFlags = bothStages,
                },
            };

            const VkDescriptorSetLayoutCreateInfo sceneLayoutInfo = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                .bindingCount = 3,
                .pBindings = sceneBindings,
            };

            if (vkCreateDescriptorSetLayout(context.device, &sceneLayoutInfo, nullptr,
                &sceneDescriptorSetLayout) != VK_SUCCESS) {
                std::cerr << "Failed to create scene descriptor set layout\n";
                return false;
            }

            const VkDescriptorSetLayoutBinding objectBinding = {
                .binding = 0,
                .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                .descriptorCount = 1,
                .stageFlags = bothStages,
            };

            const VkDescriptorSetLayoutCreateInfo objectLayoutInfo = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                .bindingCount = 1,
                .pBindings = &objectBinding,
            };

            if (vkCreateDescriptorSetLayout(context.device, &objectLayoutInfo, nullptr,
                &objectDescriptorSetLayout) != VK_SUCCESS) {
                std::cerr << "Failed to create object descriptor set layout\n";
                return false;
            }

            const VkDescriptorPoolSize poolSizes[2] = {
                {.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 2 },
                {.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2 },
            };

            const VkDescriptorPoolCreateInfo poolInfo = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                .maxSets = 2,
                .poolSizeCount = 2,
                .pPoolSizes = poolSizes,
            };

            if (vkCreateDescriptorPool(context.device, &poolInfo, nullptr, &descriptorPool) != VK_SUCCESS) {
                std::cerr << "Failed to create descriptor pool\n";
                return false;
            }

            if (!createHostBuffer(sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, sceneUniformBuffer) ||
                !createHostBuffer(sizeof(GpuPointLight) * max_point_lights, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, pointLightBuffer) ||
                !createHostBuffer(sizeof(GpuSpotLight) * max_spot_lights, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, spotLightBuffer) ||
                !createHostBuffer(sizeof(ObjectUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, objectUniformBuffer)) {
                return false;
            }

            const VkDescriptorSetAllocateInfo sceneAllocateInfo = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                .descriptorPool = descriptorPool,
                .descriptorSetCount = 1,
                .pSetLayouts = &sceneDescriptorSetLayout,
            };

            const VkDescriptorSetAllocateInfo objectAllocateInfo = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                .descriptorPool = descriptorPool,
                .descriptorSetCount = 1,
                .pSetLayouts = &objectDescriptorSetLayout,
            };

            if (vkAllocateDescriptorSets(context.device, &sceneAllocateInfo, &sceneDescriptorSet) != VK_SUCCESS ||
                vkAllocateDescriptorSets(context.device, &objectAllocateInfo, &objectDescriptorSet) != VK_SUCCESS) {
                std::cerr << "Failed to allocate descriptor sets\n";
                return false;
            }

            const VkDescriptorBufferInfo sceneBufferInfo = {
                .buffer = sceneUniformBuffer.buffer,
                .offset = 0,
                .range = sizeof(SceneUniforms),
            };

            const VkDescriptorBufferInfo pointBufferInfo = {
                .buffer = pointLightBuffer.buffer,
                .offset = 0,
                .range = pointLightBuffer.size,
            };

            const VkDescriptorBufferInfo spotBufferInfo = {
                .buffer = spotLightBuffer.buffer,
                .offset = 0,
                .range = spotLightBuffer.size,
            };

            const VkDescriptorBufferInfo objectBufferInfo = {
                .buffer = objectUniformBuffer.buffer,
                .offset = 0,
                .range = sizeof(ObjectUniforms),
            };

            const VkWriteDescriptorSet writes[4] = {
                {
                    .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    .dstSet = sceneDescriptorSet,
                    .dstBinding = 0,
                    .descriptorCount = 1,
                    .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                    .pBufferInfo = &sceneBufferInfo,
                },
                {
                    .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    .dstSet = sceneDescriptorSet,
                    .dstBinding = 1,
                    .descriptorCount = 1,
                    .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    .pBufferInfo = &pointBufferInfo,
                },
                {
                    .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    .dstSet = sceneDescriptorSet,
                    .dstBinding = 2,
                    .descriptorCount = 1,
                    .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    .pBufferInfo = &spotBufferInfo,
                },
                {
                    .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    .dstSet = objectDescriptorSet,
                    .dstBinding = 0,
                    .descriptorCount = 1,
                    .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                    .pBufferInfo = &objectBufferInfo,
                },
            };

            vkUpdateDescriptorSets(context.device, 4, writes, 0, nullptr);
            return true;
        }

        bool createPipeline() {
            const VkDescriptorSetLayout setLayouts[2] = {
                sceneDescriptorSetLayout,
                objectDescriptorSetLayout,
            };

            const VkPipelineLayoutCreateInfo pipelineLayoutInfo = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                .setLayoutCount = 2,
                .pSetLayouts = setLayouts,
            };

            if (vkCreatePipelineLayout(context.device, &pipelineLayoutInfo, nullptr,
                &pipelineLayout) != VK_SUCCESS) {
                std::cerr << "Failed to create pipeline layout\n";
                return false;
            }

            if (!loadShaderModule("torus.vert.spv", vertexShader) ||
                !loadShaderModule("torus.frag.spv", fragmentShader)) {
                return false;
            }

            const VkPipelineShaderStageCreateInfo stages[] = {
                {
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    .stage = VK_SHADER_STAGE_VERTEX_BIT,
                    .module = vertexShader,
                    .pName = "main",
                },
                {
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
                    .module = fragmentShader,
                    .pName = "main",
                },
            };

            const VkVertexInputBindingDescription binding = {
                .binding = 0,
                .stride = sizeof(TorusVertex),
                .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
            };

            const VkVertexInputAttributeDescription attributes[2] = {
                {
                    .location = 0,
                    .binding = 0,
                    .format = VK_FORMAT_R32G32B32_SFLOAT,
                    .offset = static_cast<uint32_t>(offsetof(TorusVertex, x)),
                },
                {
                    .location = 1,
                    .binding = 0,
                    .format = VK_FORMAT_R32G32B32_SFLOAT,
                    .offset = static_cast<uint32_t>(offsetof(TorusVertex, nx)),
                },
            };

            const VkPipelineVertexInputStateCreateInfo vertexInput = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
                .vertexBindingDescriptionCount = 1,
                .pVertexBindingDescriptions = &binding,
                .vertexAttributeDescriptionCount = 2,
                .pVertexAttributeDescriptions = attributes,
            };

            const VkPipelineInputAssemblyStateCreateInfo inputAssembly = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            };

            const VkPipelineViewportStateCreateInfo viewportState = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
                .viewportCount = 1,
                .scissorCount = 1,
            };

            const VkPipelineRasterizationStateCreateInfo raster = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                .polygonMode = VK_POLYGON_MODE_FILL,
                .cullMode = VK_CULL_MODE_NONE,
                .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
                .lineWidth = 1.0f,
            };

            const VkPipelineMultisampleStateCreateInfo multisampleState = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
            };

            const VkPipelineDepthStencilStateCreateInfo depth = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
                .depthTestEnable = VK_TRUE,
                .depthWriteEnable = VK_TRUE,
                .depthCompareOp = VK_COMPARE_OP_LESS,
            };

            const VkPipelineColorBlendAttachmentState blendAttachment = {
                .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
            };

            const VkPipelineColorBlendStateCreateInfo blend = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                .attachmentCount = 1,
                .pAttachments = &blendAttachment,
            };

            const VkDynamicState dynamicStates[2] = {
                VK_DYNAMIC_STATE_VIEWPORT,
                VK_DYNAMIC_STATE_SCISSOR,
            };

            const VkPipelineDynamicStateCreateInfo dynamicState = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                .dynamicStateCount = 2,
                .pDynamicStates = dynamicStates,
            };

            const VkGraphicsPipelineCreateInfo pipelineInfo = {
                .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                .stageCount = 2,
                .pStages = stages,
                .pVertexInputState = &vertexInput,
                .pInputAssemblyState = &inputAssembly,
                .pViewportState = &viewportState,
                .pRasterizationState = &raster,
                .pMultisampleState = &multisampleState,
                .pDepthStencilState = &depth,
                .pColorBlendState = &blend,
                .pDynamicState = &dynamicState,
                .layout = pipelineLayout,
                .renderPass = context.render_pass,
            };

            if (vkCreateGraphicsPipelines(context.device, nullptr, 1, &pipelineInfo,
                nullptr, &pipeline) != VK_SUCCESS) {
                std::cerr << "Failed to create graphics pipeline\n";
                return false;
            }
            return true;
        }

        void destroyResources() {
            destroyBuffer(vertexBuffer);
            destroyBuffer(indexBuffer);
            destroyBuffer(sceneUniformBuffer);
            destroyBuffer(pointLightBuffer);
            destroyBuffer(spotLightBuffer);
            destroyBuffer(objectUniformBuffer);

            vkDestroyPipeline(context.device, pipeline, nullptr);
            vkDestroyShaderModule(context.device, vertexShader, nullptr);
            vkDestroyShaderModule(context.device, fragmentShader, nullptr);
            vkDestroyPipelineLayout(context.device, pipelineLayout, nullptr);

            vkDestroyDescriptorPool(context.device, descriptorPool, nullptr);
            vkDestroyDescriptorSetLayout(context.device, sceneDescriptorSetLayout, nullptr);
            vkDestroyDescriptorSetLayout(context.device, objectDescriptorSetLayout, nullptr);

            pipeline = nullptr;
            vertexShader = nullptr;
            fragmentShader = nullptr;
            pipelineLayout = nullptr;
            descriptorPool = nullptr;
            sceneDescriptorSetLayout = nullptr;
            objectDescriptorSetLayout = nullptr;
        }

        Mat4 makeModelMatrix() {
            const float t = static_cast<float>(animationTime);

            Vec3 animatedOffset{};
            Vec3 animatedRotationDegrees{};

            if (animateObject) {
                animatedOffset = {
                    trajectoryRadius * std::cos(t),
                    trajectoryVerticalAmplitude * std::sin(trajectoryVerticalFrequency * t),
                    trajectoryDepthAmplitude * std::sin(trajectoryDepthFrequency * t),
                };

                animatedRotationDegrees = {
                    animatedRotationSpeedDegrees.x * t,
                    animatedRotationSpeedDegrees.y * t,
                    animatedRotationSpeedDegrees.z * t,
                };
            }

            const Vec3 finalPosition = lab_math::add(objectPosition, animatedOffset);
            const Vec3 finalRotationDegrees = lab_math::add(objectRotationDegrees, animatedRotationDegrees);

            const Mat4 S = lab_math::scaleMatrix(objectScale);
            const Mat4 Rx = lab_math::rotateX(lab_math::radians(finalRotationDegrees.x));
            const Mat4 Ry = lab_math::rotateY(lab_math::radians(finalRotationDegrees.y));
            const Mat4 Rz = lab_math::rotateZ(lab_math::radians(finalRotationDegrees.z));
            const Mat4 T = lab_math::translate(finalPosition);

            return lab_math::multiply(T, lab_math::multiply(Rz, lab_math::multiply(Ry, lab_math::multiply(Rx, S))));
        }

        Mat4 makeProjectionMatrix() {
            const float aspect = static_cast<float>(context.swapchain_extent.width) /
                static_cast<float>(context.swapchain_extent.height);

            if (projectionType == ProjectionType::Orthographic) {
                const float halfHeight = orthographicHeight * 0.5f;
                const float halfWidth = halfHeight * aspect;

                return lab_math::orthographic(-halfWidth, halfWidth,
                    -halfHeight, halfHeight,
                    nearPlane, farPlane);
            }

            return lab_math::perspective(lab_math::radians(perspectiveFovDegrees),
                aspect, nearPlane, farPlane);
        }

        Mat4 makeViewMatrix() {
            return lab_math::viewMatrix(cameraPosition,
                lab_math::radians(cameraYawDegrees),
                lab_math::radians(cameraPitchDegrees),
                lab_math::radians(cameraRollDegrees));
        }

        void moveCamera(const Vec3& localAxis, float distance) {
            const Mat4 rotation = lab_math::cameraRotation(lab_math::radians(cameraYawDegrees),
                lab_math::radians(cameraPitchDegrees),
                lab_math::radians(cameraRollDegrees));

            const Vec3 worldAxis = lab_math::transformDirection(rotation, localAxis);
            cameraPosition = lab_math::add(cameraPosition, lab_math::scale(worldAxis, distance));
        }

        void drawProjectionUI() {
            if (!ImGui::CollapsingHeader("Projection", ImGuiTreeNodeFlags_DefaultOpen)) {
                return;
            }

            int projection = static_cast<int>(projectionType);
            const char* projectionItems[] = { "Perspective", "Orthographic" };

            if (ImGui::Combo("Projection type", &projection, projectionItems, 2)) {
                projectionType = static_cast<ProjectionType>(projection);
            }

            if (projectionType == ProjectionType::Perspective) {
                ImGui::SliderFloat("FOV Y", &perspectiveFovDegrees, 25.0f, 100.0f, "%.1f deg");
            }
            else {
                ImGui::SliderFloat("Ortho area height", &orthographicHeight, 4.0f, 15.0f, "%.2f");
            }

            if (ImGui::SliderFloat("Near", &nearPlane, 0.01f, 19.9f, "%.2f")) {
                nearPlane = std::max(std::min(nearPlane, farPlane - 0.01f), 0.01f);
            }

            if (ImGui::SliderFloat("Far", &farPlane, 0.05f, 200.0f, "%.2f")) {
                farPlane = std::min(std::max(farPlane, nearPlane + 0.01f), 200.0f);
            }
        }

        void drawObjectWindow() {
            ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_FirstUseEver);
            ImGui::SetNextWindowSize(ImVec2(340.0f, 430.0f), ImGuiCond_FirstUseEver);
            ImGui::Begin("Vulkan Lab 2 - Torus");

            if (ImGui::CollapsingHeader("Animation & Trajectory", ImGuiTreeNodeFlags_DefaultOpen)) {
                if (ImGui::Button(animationPlaying ? "Pause" : "Play")) {
                    animationPlaying = !animationPlaying;
                }
                ImGui::SameLine();
                if (ImGui::Button("Reset time")) {
                    resetAnimationRequested = true;
                }

                ImGui::Checkbox("Animate torus", &animateObject);
                ImGui::SliderFloat("Speed", &animationSpeed, 0.0f, 3.0f, "%.2fx");
                ImGui::SliderFloat("Trajectory radius", &trajectoryRadius, 0.0f, 2.5f, "%.2f");
                ImGui::SliderFloat("Y amplitude", &trajectoryVerticalAmplitude, 0.0f, 2.5f, "%.2f");
                ImGui::SliderFloat("Z amplitude", &trajectoryDepthAmplitude, 0.0f, 2.0f, "%.2f");
                ImGui::SliderFloat("Y frequency", &trajectoryVerticalFrequency, 0.1f, 5.0f, "%.2f");
                ImGui::SliderFloat("Z frequency", &trajectoryDepthFrequency, 0.1f, 3.0f, "%.2f");
                ImGui::DragFloat3("Rotation speed", &animatedRotationSpeedDegrees.x,
                    1.0f, -180.0f, 180.0f, "%.1f deg/s");
            }

            if (ImGui::CollapsingHeader("Transform", ImGuiTreeNodeFlags_DefaultOpen)) {
                ImGui::DragFloat3("Position", &objectPosition.x, 0.01f, -10.0f, 10.0f, "%.2f");
                ImGui::DragFloat3("Rotation", &objectRotationDegrees.x, 1.0f, -360.0f, 360.0f, "%.1f deg");
                ImGui::DragFloat3("Scale", &objectScale.x, 0.01f, 0.1f, 4.0f, "%.2f");
            }

            if (ImGui::CollapsingHeader("Material (Blinn-Phong)", ImGuiTreeNodeFlags_DefaultOpen)) {
                ImGui::ColorEdit3("Albedo (Kd)", albedo);
                ImGui::ColorEdit3("Specular color (Ks)", specularColor);
                ImGui::SliderFloat("Shininess (alpha)", &shininess, 1.0f, 256.0f, "%.1f",
                    ImGuiSliderFlags_Logarithmic);
                ImGui::SliderFloat("Vertex colors", &vertexColorStrength, 0.0f, 1.0f, "%.2f");
            }

            ImGui::End();
        }

        void drawCameraWindow() {
            ImGui::SetNextWindowPos(ImVec2(10.0f, 450.0f), ImGuiCond_FirstUseEver);
            ImGui::SetNextWindowSize(ImVec2(340.0f, 260.0f), ImGuiCond_FirstUseEver);
            ImGui::Begin("Vulkan Lab 2 - Camera");

            if (ImGui::CollapsingHeader("Transform", ImGuiTreeNodeFlags_DefaultOpen)) {
                ImGui::DragFloat3("Position", &cameraPosition.x, 0.05f, -100.0f, 100.0f, "%.2f");
                ImGui::DragFloat("Yaw (around Y)", &cameraYawDegrees, 0.5f, -360.0f, 360.0f, "%.1f deg");
                ImGui::DragFloat("Pitch (around X)", &cameraPitchDegrees, 0.5f, -360.0f, 360.0f, "%.1f deg");
                ImGui::DragFloat("Roll (around Z)", &cameraRollDegrees, 0.5f, -360.0f, 360.0f, "%.1f deg");

                if (ImGui::Button("Reset camera")) {
                    cameraPosition = defaultCameraPosition;
                    cameraYawDegrees = 0.0f;
                    cameraPitchDegrees = 0.0f;
                    cameraRollDegrees = 0.0f;
                }
            }

            if (ImGui::CollapsingHeader("Move relative to camera", ImGuiTreeNodeFlags_DefaultOpen)) {
                ImGui::SliderFloat("Step", &cameraMoveStep, 0.01f, 2.0f, "%.2f");

                if (ImGui::Button("Forward")) { moveCamera({ 0.0f, 0.0f, 1.0f }, cameraMoveStep); }
                ImGui::SameLine();
                if (ImGui::Button("Back")) { moveCamera({ 0.0f, 0.0f, 1.0f }, -cameraMoveStep); }
                ImGui::SameLine();
                if (ImGui::Button("Left")) { moveCamera({ 1.0f, 0.0f, 0.0f }, -cameraMoveStep); }
                ImGui::SameLine();
                if (ImGui::Button("Right")) { moveCamera({ 1.0f, 0.0f, 0.0f }, cameraMoveStep); }

                if (ImGui::Button("Up")) { moveCamera({ 0.0f, 1.0f, 0.0f }, -cameraMoveStep); }
                ImGui::SameLine();
                if (ImGui::Button("Down")) { moveCamera({ 0.0f, 1.0f, 0.0f }, cameraMoveStep); }
            }

            drawProjectionUI();

            ImGui::End();
        }

        void drawLightColorAndIntensity(float color[3], float& intensity) {
            ImGui::ColorEdit3("Color", color);
            ImGui::DragFloat("Intensity", &intensity, 0.1f, 0.0f, 1000.0f, "%.1f");
        }

        void drawPointLightsUI() {
            if (!ImGui::CollapsingHeader("Point lights", ImGuiTreeNodeFlags_DefaultOpen)) {
                return;
            }

            ImGui::Text("Count: %d / %u", static_cast<int>(pointLights.size()), max_point_lights);

            ImGui::BeginDisabled(pointLights.size() >= max_point_lights);
            if (ImGui::Button("Add point light")) {
                PointLight light;
                light.position = sceneCenter;
                pointLights.push_back(light);
            }
            ImGui::EndDisabled();

            int removeIndex = -1;

            for (int i = 0; i < static_cast<int>(pointLights.size()); ++i) {
                PointLight& light = pointLights[i];

                ImGui::PushID(i);

                char label[32];
                std::snprintf(label, sizeof(label), "Point light %d", i + 1);

                if (ImGui::TreeNode(label)) {
                    ImGui::DragFloat3("Position", &light.position.x, 0.05f, -50.0f, 50.0f, "%.2f");
                    drawLightColorAndIntensity(light.color, light.intensity);

                    if (ImGui::Button("Remove")) {
                        removeIndex = i;
                    }

                    ImGui::TreePop();
                }

                ImGui::PopID();
            }

            if (removeIndex >= 0) {
                pointLights.erase(pointLights.begin() + removeIndex);
            }
        }

        void drawSpotLightsUI() {
            if (!ImGui::CollapsingHeader("Spot lights", ImGuiTreeNodeFlags_DefaultOpen)) {
                return;
            }

            ImGui::Text("Count: %d / %u", static_cast<int>(spotLights.size()), max_spot_lights);

            ImGui::BeginDisabled(spotLights.size() >= max_spot_lights);
            if (ImGui::Button("Add spot light")) {
                SpotLight light;
                light.position = sceneCenter;
                spotLights.push_back(light);
            }
            ImGui::EndDisabled();

            int removeIndex = -1;

            for (int i = 0; i < static_cast<int>(spotLights.size()); ++i) {
                SpotLight& light = spotLights[i];

                ImGui::PushID(i);

                char label[32];
                std::snprintf(label, sizeof(label), "Spot light %d", i + 1);

                if (ImGui::TreeNode(label)) {
                    ImGui::DragFloat3("Position", &light.position.x, 0.05f, -50.0f, 50.0f, "%.2f");
                    ImGui::DragFloat("Yaw (around Y)", &light.yawDegrees, 0.5f, -360.0f, 360.0f, "%.1f deg");
                    ImGui::DragFloat("Pitch (-90 = down)", &light.pitchDegrees, 0.5f, -90.0f, 90.0f, "%.1f deg");

                    drawLightColorAndIntensity(light.color, light.intensity);

                    if (ImGui::SliderFloat("Inner angle", &light.innerAngleDegrees, 0.0f, 89.0f, "%.1f deg")) {
                        light.outerAngleDegrees = std::max(light.outerAngleDegrees, light.innerAngleDegrees);
                    }
                    if (ImGui::SliderFloat("Outer angle", &light.outerAngleDegrees, 1.0f, 89.0f, "%.1f deg")) {
                        light.innerAngleDegrees = std::min(light.innerAngleDegrees, light.outerAngleDegrees);
                    }

                    if (ImGui::Button("Remove")) {
                        removeIndex = i;
                    }

                    ImGui::TreePop();
                }

                ImGui::PopID();
            }

            if (removeIndex >= 0) {
                spotLights.erase(spotLights.begin() + removeIndex);
            }
        }

        void drawLightingWindow() {
            ImGui::SetNextWindowPos(ImVec2(930.0f, 10.0f), ImGuiCond_FirstUseEver);
            ImGui::SetNextWindowSize(ImVec2(340.0f, 700.0f), ImGuiCond_FirstUseEver);
            ImGui::Begin("Vulkan Lab 2 - Lighting");

            ImGui::TextWrapped("World axes: +X right, +Y DOWN, +Z forward (into the screen).");

            if (ImGui::CollapsingHeader("Ambient light", ImGuiTreeNodeFlags_DefaultOpen)) {
                ImGui::ColorEdit3("Ambient color", ambientColor);
                ImGui::SliderFloat("Ambient intensity", &ambientIntensity, 0.0f, 1.0f, "%.3f");
            }

            if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
                ImGui::Checkbox("Enabled", &directionalEnabled);
                ImGui::ColorEdit3("Directional color", directionalColor);
                ImGui::DragFloat("Directional intensity", &directionalIntensity, 0.01f, 0.0f, 10.0f, "%.2f");
                ImGui::DragFloat("Yaw (around Y)", &directionalYawDegrees, 0.5f, -360.0f, 360.0f, "%.1f deg");
                ImGui::DragFloat("Pitch (-90 = down)", &directionalPitchDegrees, 0.5f, -90.0f, 90.0f, "%.1f deg");

                const Vec3 d = lab_math::directionFromYawPitch(lab_math::radians(directionalYawDegrees),
                    lab_math::radians(directionalPitchDegrees));
                ImGui::Text("Light travels along: (%.2f, %.2f, %.2f)", d.x, d.y, d.z);
            }

            drawPointLightsUI();
            drawSpotLightsUI();

            ImGui::End();
        }

        void updateSceneUniform() {
            SceneUniforms scene{};

            const Mat4 viewProjection = lab_math::multiply(makeProjectionMatrix(), makeViewMatrix());
            lab_math::toColumnMajor(viewProjection, scene.viewProjection);

            scene.cameraPosition[0] = cameraPosition.x;
            scene.cameraPosition[1] = cameraPosition.y;
            scene.cameraPosition[2] = cameraPosition.z;

            const Vec3 dir = lab_math::directionFromYawPitch(lab_math::radians(directionalYawDegrees),
                lab_math::radians(directionalPitchDegrees));
            scene.directionalDirection[0] = dir.x;
            scene.directionalDirection[1] = dir.y;
            scene.directionalDirection[2] = dir.z;

            const float directionalScale = directionalEnabled ? directionalIntensity : 0.0f;
            for (int i = 0; i < 3; ++i) {
                scene.directionalColor[i] = directionalColor[i] * directionalScale;
                scene.ambientLight[i] = ambientColor[i] * ambientIntensity;
            }

            scene.pointLightCount = static_cast<uint32_t>(pointLights.size());
            scene.spotLightCount = static_cast<uint32_t>(spotLights.size());
            scene.vertexColorStrength = vertexColorStrength;

            writeBuffer(sceneUniformBuffer, &scene, sizeof(scene));
        }

        void updateLightBuffers() {
            std::vector<GpuPointLight> gpuPoints;
            gpuPoints.reserve(pointLights.size());

            for (const PointLight& light : pointLights) {
                GpuPointLight gpu{};
                gpu.position[0] = light.position.x;
                gpu.position[1] = light.position.y;
                gpu.position[2] = light.position.z;
                gpu.intensity = light.intensity;
                gpu.color[0] = light.color[0];
                gpu.color[1] = light.color[1];
                gpu.color[2] = light.color[2];
                gpuPoints.push_back(gpu);
            }

            if (!gpuPoints.empty()) {
                writeBuffer(pointLightBuffer, gpuPoints.data(), sizeof(GpuPointLight) * gpuPoints.size());
            }

            std::vector<GpuSpotLight> gpuSpots;
            gpuSpots.reserve(spotLights.size());

            for (const SpotLight& light : spotLights) {
                const Vec3 dir = lab_math::directionFromYawPitch(lab_math::radians(light.yawDegrees),
                    lab_math::radians(light.pitchDegrees));

                GpuSpotLight gpu{};
                gpu.position[0] = light.position.x;
                gpu.position[1] = light.position.y;
                gpu.position[2] = light.position.z;
                gpu.intensity = light.intensity;
                gpu.color[0] = light.color[0];
                gpu.color[1] = light.color[1];
                gpu.color[2] = light.color[2];
                gpu.direction[0] = dir.x;
                gpu.direction[1] = dir.y;
                gpu.direction[2] = dir.z;
                gpu.cosInner = std::cos(lab_math::radians(light.innerAngleDegrees));
                gpu.cosOuter = std::cos(lab_math::radians(light.outerAngleDegrees));
                gpuSpots.push_back(gpu);
            }

            if (!gpuSpots.empty()) {
                writeBuffer(spotLightBuffer, gpuSpots.data(), sizeof(GpuSpotLight) * gpuSpots.size());
            }
        }

        void updateObjectUniform() {
            ObjectUniforms object{};

            lab_math::toColumnMajor(makeModelMatrix(), object.model);

            for (int i = 0; i < 3; ++i) {
                object.albedo[i] = albedo[i];
                object.specular[i] = specularColor[i];
            }
            object.shininess = shininess;

            writeBuffer(objectUniformBuffer, &object, sizeof(object));
        }

        void addPointLight(float x, float y, float z, float r, float g, float b, float intensity) {
            PointLight light;
            light.position = { x, y, z };
            light.color[0] = r;
            light.color[1] = g;
            light.color[2] = b;
            light.intensity = intensity;
            pointLights.push_back(light);
        }

    }

    bool initialize([[maybe_unused]] GLFWwindow* window) {
        addPointLight(-5.0f, 0.0f, 4.5f, 1.0f, 0.55f, 0.40f, 8.0f);
        addPointLight(5.0f, 0.0f, 4.5f, 0.45f, 0.70f, 1.0f, 8.0f);
        addPointLight(-5.0f, 0.0f, 9.0f, 0.60f, 1.0f, 0.60f, 8.0f);
        addPointLight(5.0f, 0.0f, 9.0f, 1.0f, 0.90f, 0.50f, 8.0f);

        SpotLight lamp;
        lamp.position = { 0.0f, -3.5f, 6.5f };
        lamp.yawDegrees = 0.0f;
        lamp.pitchDegrees = -90.0f;
        lamp.intensity = 15.0f;
        lamp.innerAngleDegrees = 25.0f;
        lamp.outerAngleDegrees = 40.0f;
        spotLights.push_back(lamp);

        if (!createMesh() || !createDescriptors() || !createPipeline()) {
            destroyResources();
            return false;
        }

        previousWallTime = 0.0;
        animationTime = 0.0;
        return true;
    }

    void shutdown() {
        vkQueueWaitIdle(context.graphics_queue);
        destroyResources();
    }

    void update(double time) {
        double delta = std::min(time - previousWallTime, 0.1);
        previousWallTime = time;

        drawObjectWindow();
        drawLightingWindow();
        drawCameraWindow();

        if (resetAnimationRequested) {
            animationTime = 0.0;
            resetAnimationRequested = false;
        }
        else if (animationPlaying) {
            animationTime += delta * animationSpeed;
        }
    }

    void render(const graphics::internal::FrameData& fd) {
        updateSceneUniform();
        updateLightBuffers();
        updateObjectUniform();

        vkResetCommandBuffer(fd.command_buffer, 0);

        const VkCommandBufferBeginInfo commandBufferBegin = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };

        if (vkBeginCommandBuffer(fd.command_buffer, &commandBufferBegin) != VK_SUCCESS) {
            std::cerr << "Failed to begin application command buffer\n";
            return;
        }

        const VkClearValue clearValues[] = {
            {.color = {.float32 = {0.035f, 0.04f, 0.055f, 1.0f} } },
            {.depthStencil = {1.0f, 0} },
        };

        const VkRenderPassBeginInfo renderPassBegin = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = context.render_pass,
            .framebuffer = fd.framebuffer,
            .renderArea = {.extent = context.swapchain_extent },
            .clearValueCount = 2,
            .pClearValues = clearValues,
        };

        vkCmdBeginRenderPass(fd.command_buffer, &renderPassBegin, VK_SUBPASS_CONTENTS_INLINE);

        const VkViewport viewport = {
            .x = 0.0f,
            .y = 0.0f,
            .width = static_cast<float>(context.swapchain_extent.width),
            .height = static_cast<float>(context.swapchain_extent.height),
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
        };

        const VkRect2D scissor = { .extent = context.swapchain_extent };

        vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
        vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

        const VkDescriptorSet descriptorSets[2] = { sceneDescriptorSet, objectDescriptorSet };
        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
            pipelineLayout, 0, 2, descriptorSets, 0, nullptr);

        const VkDeviceSize vertexBufferOffset = 0;
        vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertexBuffer.buffer, &vertexBufferOffset);
        vkCmdBindIndexBuffer(fd.command_buffer, indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(fd.command_buffer, indexCount, 1, 0, 0, 0);

        vkCmdEndRenderPass(fd.command_buffer);

        if (vkEndCommandBuffer(fd.command_buffer) != VK_SUCCESS) {
            std::cerr << "Failed to end application command buffer\n";
        }
    }

}