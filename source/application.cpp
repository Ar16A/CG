#include "application.hpp"
#include "math.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <imgui.h>

#include "lodepng.hpp"
#include "torus.h"

namespace application {

    namespace {

        const auto& context = graphics::internal::context;

        using lab_math::Mat4;
        using lab_math::Vec3;

        const uint32_t torus_count = 1;
        const uint32_t max_models = 16;
        const uint32_t max_point_lights = 8;
        const VkDeviceSize staging_buffer_size = 64ull * 1024ull * 1024ull;

        const int texture_black = 0;
        const int texture_white = 1;
        const int texture_checker = 2;
        const int texture_rings = 3;

        // --- Texture subsystem constants ---
        namespace fs = std::filesystem;

#ifndef TEXTURE_DIR
#define TEXTURE_DIR "textures"
#endif

        constexpr const char* texture_folder_name = "textures";
        constexpr int service_texture_count = 4;
        constexpr uint32_t max_texture_side = 8192;
        constexpr size_t max_png_file_bytes = 32ull * 1024ull * 1024ull;

        fs::path textureRoot;
        std::vector<std::string> textureLog;

        struct Vertex {
            float position[3];
            float normal[3];
            float uv[2];
        };
        static_assert(sizeof(Vertex) == 32, "vertex layout mismatch");
        static_assert(offsetof(Vertex, normal) == 12, "vertex layout mismatch");
        static_assert(offsetof(Vertex, uv) == 24, "vertex layout mismatch");

        struct SceneUniforms {
            float viewProjection[16];
            alignas(16) float cameraPosition[3];
            alignas(16) float directionalDirection[3];
            alignas(16) float directionalColor[3];
            alignas(16) float ambientLight[3];
            uint32_t pointLightCount;
        };

        static_assert(offsetof(SceneUniforms, cameraPosition) == 64, "std140 layout mismatch");
        static_assert(offsetof(SceneUniforms, directionalDirection) == 80, "std140 layout mismatch");
        static_assert(offsetof(SceneUniforms, directionalColor) == 96, "std140 layout mismatch");
        static_assert(offsetof(SceneUniforms, ambientLight) == 112, "std140 layout mismatch");
        static_assert(offsetof(SceneUniforms, pointLightCount) == 124, "std140 layout mismatch");
        static_assert(sizeof(SceneUniforms) == 128, "std140 layout mismatch");

        struct ObjectUniforms {
            float model[16];
            alignas(16) float albedo[3];
            alignas(16) float specular[3];
            alignas(16) float shininess;
            float padding0;
            float padding1;
            float padding2;
        };

        static_assert(offsetof(ObjectUniforms, albedo) == 64, "std140 layout mismatch");
        static_assert(offsetof(ObjectUniforms, specular) == 80, "std140 layout mismatch");
        static_assert(offsetof(ObjectUniforms, shininess) == 96, "std140 layout mismatch");
        static_assert(sizeof(ObjectUniforms) == 112, "std140 layout mismatch");

        struct SamplingConstants {
            int32_t mode;
            float time;
            float strength;
            float speed;
            alignas(16) float tint[3];
            float tintAmount;
        };

        static_assert(offsetof(SamplingConstants, tint) == 16, "push constant layout mismatch");
        static_assert(sizeof(SamplingConstants) == 32, "push constant layout mismatch");

        struct GpuPointLight {
            float position[3];
            float intensity;
            float color[3];
            float padding;
        };
        static_assert(sizeof(GpuPointLight) == 32, "std430 layout mismatch");

        struct GpuBuffer {
            VkBuffer buffer = nullptr;
            VmaAllocation allocation = nullptr;
            void* mapped = nullptr;
            size_t size = 0;
        };

        struct Mesh {
            GpuBuffer vertexBuffer;
            GpuBuffer indexBuffer;
            uint32_t indexCount = 0;
        };

        struct Texture {
            std::string name;
            VkImage image = nullptr;
            VmaAllocation allocation = nullptr;
            VkImageView view = nullptr;
            uint32_t width = 0;
            uint32_t height = 0;
        };

        struct Torus {
            const char* name = "";

            Vec3 position{};
            Vec3 rotationDegrees{};
            Vec3 scale{ 1.0f, 1.0f, 1.0f };

            float albedoColor[3] = { 1.0f, 1.0f, 1.0f };
            float specularColor[3] = { 1.0f, 1.0f, 1.0f };
            float shininess = 32.0f;

            int albedoTexture = texture_checker;
            bool materialDirty = true;

            int samplingMode = 0;
            float samplingStrength = 1.0f;
            float samplingSpeed = 1.0f;
            float samplingTint[3] = { 1.0f, 0.4f, 0.4f };
            float samplingTintAmount = 0.6f;

            float animationMultiplier = 1.0f;
            bool animate = true;

            Mat4 modelMatrix{};

            VkDescriptorSet materialDescriptorSet = nullptr;
        };

        VkDescriptorSetLayout sceneDescriptorSetLayout = nullptr;
        VkDescriptorSetLayout objectDescriptorSetLayout = nullptr;
        VkDescriptorSetLayout materialDescriptorSetLayout = nullptr;
        VkDescriptorPool descriptorPool = nullptr;
        VkDescriptorSet sceneDescriptorSet = nullptr;
        VkDescriptorSet objectDescriptorSet = nullptr;

        GpuBuffer sceneUniformBuffer;
        GpuBuffer pointLightBuffer;
        GpuBuffer objectUniformBuffer;
        VkDeviceSize objectUniformStride = 0;

        VkPipelineLayout pipelineLayout = nullptr;
        VkPipeline fillPipeline = nullptr;

        VkShaderModule torusVertexShader = nullptr;
        VkShaderModule torusFragmentShader = nullptr;

        VkCommandPool transferCommandPool = nullptr;
        VkCommandBuffer transferCommandBuffer = nullptr;
        VkFence transferFence = nullptr;
        GpuBuffer stagingBuffer;

        VkSampler textureSampler = nullptr;
        std::vector<Texture> textures;

        Torus tori[torus_count];
        Mesh torusMesh;

        float perspectiveFovDegrees = 55.0f;
        float nearPlane = 0.1f;
        float farPlane = 60.0f;

        const Vec3 orbitCenter{ 0.0f, 0.0f, 0.0f };
        float cameraDistance = 7.0f;
        float cameraYawDegrees = 0.0f;
        float cameraPitchDegrees = 15.0f;

        float ambientColor[3] = { 1.0f, 1.0f, 1.0f };
        float ambientIntensity = 0.08f;

        float directionalColor[3] = { 1.0f, 1.0f, 1.0f };
        float directionalIntensity = 1.0f;
        float directionalYawDegrees = 0.0f;
        float directionalPitchDegrees = -45.0f;

        std::vector<GpuPointLight> pointLights;

        float markerOrbitRadius = 3.0f;
        float lightOrbitSpeed = 0.6f;

        bool animationPlaying = true;
        float animationSpeed = 1.0f;

        double previousWallTime = 0.0;
        double animationTime = 0.0;

        std::string textureStatus;

        const char* samplingModeNames[] = {
            "None",
            "Wave distortion",
            "Swirl",
            "Kaleidoscope",
            "Anaglyph (red/cyan)",
            "Ghosting (multi-sample)",
            "Threshold",
        };
        const int samplingModeCount = 7;

        // Forward declarations
        void destroyTexture(Texture& texture);
        void updateMaterialDescriptor(Torus& torus);
        bool createTexture(const std::string& name, const uint8_t* pixels, uint32_t width, uint32_t height);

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

            if (vmaCreateBuffer(context.allocator, &bufferInfo, &allocationInfo,
                &result.buffer, &result.allocation,
                nullptr) != VK_SUCCESS) {
                std::cerr << "Failed to create Vulkan buffer\n";
                return false;
            }

            if (vmaMapMemory(context.allocator, result.allocation, &result.mapped) != VK_SUCCESS) {
                std::cerr << "Failed to map buffer memory\n";
                return false;
            }
            result.size = size;

            return true;
        }

        bool createDeviceBuffer(size_t size, VkBufferUsageFlags usage, GpuBuffer& result) {
            const VkBufferCreateInfo bufferInfo = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = size,
                .usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            };

            const VmaAllocationCreateInfo allocationInfo = {
                .usage = VMA_MEMORY_USAGE_AUTO,
                .requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            };

            if (vmaCreateBuffer(context.allocator, &bufferInfo, &allocationInfo,
                &result.buffer, &result.allocation,
                nullptr) != VK_SUCCESS) {
                std::cerr << "Failed to create Vulkan device buffer\n";
                return false;
            }

            result.mapped = nullptr;
            result.size = size;

            return true;
        }

        void destroyBuffer(GpuBuffer& buffer) {
            if (buffer.buffer != nullptr) {
                vmaDestroyBuffer(context.allocator, buffer.buffer, buffer.allocation);
                buffer.buffer = nullptr;
                buffer.allocation = nullptr;
                buffer.mapped = nullptr;
            }
        }

        bool loadShaderModule(const char* path, VkShaderModule& shaderModule) {
            std::ifstream file(path, std::ios::binary | std::ios::ate);
            if (!file) {
                std::cerr << "Failed to open shader: " << path << '\n';
                return false;
            }

            const std::streamsize fileSize = file.tellg();
            std::vector<uint32_t> code(static_cast<size_t>(fileSize / sizeof(uint32_t)));

            file.seekg(0);
            file.read(reinterpret_cast<char*>(code.data()), fileSize);
            file.close();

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

        bool createTransferResources() {
            const VkCommandPoolCreateInfo poolInfo = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                .queueFamilyIndex = context.graphics_queue_index,
            };

            if (vkCreateCommandPool(context.device, &poolInfo, nullptr, &transferCommandPool) != VK_SUCCESS) {
                std::cerr << "Failed to create transfer command pool\n";
                return false;
            }

            const VkCommandBufferAllocateInfo allocateInfo = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                .commandPool = transferCommandPool,
                .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                .commandBufferCount = 1,
            };

            if (vkAllocateCommandBuffers(context.device, &allocateInfo, &transferCommandBuffer) != VK_SUCCESS) {
                std::cerr << "Failed to allocate transfer command buffer\n";
                return false;
            }

            const VkFenceCreateInfo fenceInfo = {
                .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            };

            if (vkCreateFence(context.device, &fenceInfo, nullptr, &transferFence) != VK_SUCCESS) {
                std::cerr << "Failed to create transfer fence\n";
                return false;
            }

            return createHostBuffer(staging_buffer_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, stagingBuffer);
        }

        bool beginTransfer() {
            vkResetCommandBuffer(transferCommandBuffer, 0);

            const VkCommandBufferBeginInfo beginInfo = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            };

            return vkBeginCommandBuffer(transferCommandBuffer, &beginInfo) == VK_SUCCESS;
        }

        bool endTransfer() {
            if (vkEndCommandBuffer(transferCommandBuffer) != VK_SUCCESS) {
                return false;
            }

            const VkSubmitInfo submitInfo = {
                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                .commandBufferCount = 1,
                .pCommandBuffers = &transferCommandBuffer,
            };

            if (vkQueueSubmit(context.graphics_queue, 1, &submitInfo, transferFence) != VK_SUCCESS) {
                return false;
            }

            vkWaitForFences(context.device, 1, &transferFence, VK_TRUE, UINT64_MAX);
            vkResetFences(context.device, 1, &transferFence);

            return true;
        }

        bool uploadToBuffer(GpuBuffer& destination, const void* data, size_t size) {
            if (size > stagingBuffer.size) {
                std::cerr << "Data does not fit into the staging buffer\n";
                return false;
            }

            std::memcpy(stagingBuffer.mapped, data, size);

            if (!beginTransfer()) {
                return false;
            }

            const VkBufferCopy region = {
                .srcOffset = 0,
                .dstOffset = 0,
                .size = size,
            };

            vkCmdCopyBuffer(transferCommandBuffer, stagingBuffer.buffer, destination.buffer, 1, &region);

            return endTransfer();
        }

        bool createTextureSampler() {
            const VkSamplerCreateInfo samplerInfo = {
                .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                .magFilter = VK_FILTER_LINEAR,
                .minFilter = VK_FILTER_LINEAR,
                .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
                .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
                .maxLod = 0.0f,
            };

            if (vkCreateSampler(context.device, &samplerInfo, nullptr, &textureSampler) != VK_SUCCESS) {
                std::cerr << "Failed to create texture sampler\n";
                return false;
            }

            return true;
        }

        // --- Texture subsystem ---

        void textureLogLine(const std::string& line) {
            textureLog.push_back(line);
            textureStatus = line;
        }

        bool hasPngExtension(const fs::path& path) {
            std::string ext = path.extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(),
                [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            return ext == ".png";
        }

        bool isTextureFolder(const fs::path& candidate) {
            std::error_code ec;
            return candidate.filename() == fs::path(texture_folder_name)
                && fs::is_directory(candidate, ec);
        }

        fs::path resolveTextureRoot() {
            std::error_code ec;
            std::vector<fs::path> candidates;
            candidates.emplace_back(TEXTURE_DIR);

            fs::path current = fs::current_path(ec);
            while (!ec && !current.empty()) {
                candidates.push_back(current / texture_folder_name);
                const fs::path parent = current.parent_path();
                if (parent == current) break;
                current = parent;
            }

            for (const fs::path& candidate : candidates) {
                if (!isTextureFolder(candidate)) continue;
                std::error_code ec2;
                const fs::path real = fs::canonical(candidate, ec2);
                return ec2 ? fs::absolute(candidate) : real;
            }
            return {};
        }

        bool isInsideTextureRoot(const fs::path& file) {
            std::error_code ec;
            const fs::path real = fs::canonical(file, ec);
            if (ec) return false;
            const fs::path relative = real.lexically_relative(textureRoot);
            return !relative.empty() && *relative.begin() != "..";
        }

        bool readWholeFile(const fs::path& path, std::vector<unsigned char>& bytes) {
            std::ifstream file(path, std::ios::binary | std::ios::ate);
            if (!file) return false;

            const std::streamoff size = file.tellg();
            if (size <= 0 || static_cast<size_t>(size) > max_png_file_bytes) return false;

            bytes.resize(static_cast<size_t>(size));
            file.seekg(0);
            file.read(reinterpret_cast<char*>(bytes.data()), size);
            return file.gcount() == static_cast<std::streamsize>(size);
        }

        bool loadTextureFromFolder(const fs::path& relative) {
            const std::string display = relative.generic_string();

            if (relative.empty() || relative.is_absolute()) {
                textureLogLine("Rejected (path is not relative to textures/): " + display);
                return false;
            }

            const fs::path full = textureRoot / relative;
            if (!isInsideTextureRoot(full)) {
                textureLogLine("Rejected (outside textures/): " + display);
                return false;
            }

            for (const Texture& texture : textures) {
                if (texture.name == display) {
                    textureLogLine("Skipped (already loaded): " + display);
                    return false;
                }
            }

            std::vector<unsigned char> png;
            if (!readWholeFile(full, png)) {
                textureLogLine("Failed to read: " + display);
                return false;
            }

            std::vector<unsigned char> pixels;
            unsigned width = 0;
            unsigned height = 0;

            const unsigned error = lodepng::decode(pixels, width, height, png.data(), png.size());
            if (error != 0) {
                textureLogLine("Failed to decode " + display + ": " + lodepng_error_text(error));
                return false;
            }

            if (width == 0 || height == 0 || width > max_texture_side || height > max_texture_side) {
                textureLogLine("Rejected (bad dimensions): " + display);
                return false;
            }
            if (static_cast<size_t>(width) * height * 4 > stagingBuffer.size) {
                textureLogLine("Rejected (does not fit staging buffer): " + display);
                return false;
            }

            if (!createTexture(display, pixels.data(), width, height)) {
                textureLogLine("GPU upload failed: " + display + " (" + textureStatus + ")");
                return false;
            }

            textureLogLine("Loaded: " + display + " (" +
                std::to_string(width) + "x" + std::to_string(height) + ")");
            return true;
        }

        void scanTextureFolder() {
            textureLog.clear();
            textureRoot = resolveTextureRoot();

            if (textureRoot.empty()) {
                textureLogLine(std::string("Folder 'textures' not found (expected at ") +
                    TEXTURE_DIR + ")");
                return;
            }

            std::error_code ec;
            fs::recursive_directory_iterator it(
                textureRoot, fs::directory_options::skip_permission_denied, ec);
            const fs::recursive_directory_iterator end;

            if (ec) {
                textureLogLine("Cannot open textures/: " + ec.message());
                return;
            }

            std::vector<fs::path> files;
            while (it != end) {
                const fs::directory_entry entry = *it;
                std::error_code fec;
                if (entry.is_regular_file(fec) && !fec && hasPngExtension(entry.path())) {
                    files.push_back(entry.path());
                }
                it.increment(ec);
                if (ec) {
                    textureLogLine("Scan interrupted: " + ec.message());
                    break;
                }
            }

            std::sort(files.begin(), files.end());

            int loaded = 0;
            for (const fs::path& file : files) {
                if (loadTextureFromFolder(file.lexically_relative(textureRoot))) ++loaded;
            }

            textureStatus = "textures/: " + std::to_string(loaded) + " of " +
                std::to_string(files.size()) + " PNG loaded";
        }

        void reloadDiskTextures() {
            if (context.device == nullptr) return;
            vkDeviceWaitIdle(context.device);

            std::string selected[torus_count];
            for (uint32_t i = 0; i < torus_count; ++i) {
                const int index = tori[i].albedoTexture;
                if (index >= service_texture_count && index < static_cast<int>(textures.size())) {
                    selected[i] = textures[index].name;
                }
            }

            for (size_t i = service_texture_count; i < textures.size(); ++i) {
                destroyTexture(textures[i]);
            }
            textures.resize(service_texture_count);

            scanTextureFolder();

            for (uint32_t i = 0; i < torus_count; ++i) {
                int index = texture_checker;
                if (!selected[i].empty()) {
                    for (size_t j = service_texture_count; j < textures.size(); ++j) {
                        if (textures[j].name == selected[i]) {
                            index = static_cast<int>(j);
                            break;
                        }
                    }
                }
                else if (tori[i].albedoTexture < service_texture_count) {
                    index = tori[i].albedoTexture;
                }
                tori[i].albedoTexture = index;
                tori[i].materialDirty = true;
                if (tori[i].materialDescriptorSet != nullptr) {
                    updateMaterialDescriptor(tori[i]);
                }
            }
        }

        // --- End of texture subsystem ---

        bool createTexture(const std::string& name, const uint8_t* pixels, uint32_t width, uint32_t height) {
            if (width == 0 || height == 0 || pixels == nullptr) {
                textureStatus = "Empty image";
                return false;
            }

            const size_t byteSize = static_cast<size_t>(width) * height * 4;

            if (byteSize > stagingBuffer.size) {
                textureStatus = "Image is too large for the staging buffer";
                return false;
            }

            Texture texture;
            texture.name = name;
            texture.width = width;
            texture.height = height;

            const VkImageCreateInfo imageInfo = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                .imageType = VK_IMAGE_TYPE_2D,
                .format = VK_FORMAT_R8G8B8A8_SRGB,
                .extent = {width, height, 1},
                .mipLevels = 1,
                .arrayLayers = 1,
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .tiling = VK_IMAGE_TILING_OPTIMAL,
                .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            };

            const VmaAllocationCreateInfo allocationInfo = {
                .usage = VMA_MEMORY_USAGE_AUTO,
                .requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            };

            if (vmaCreateImage(context.allocator, &imageInfo, &allocationInfo,
                &texture.image, &texture.allocation, nullptr) != VK_SUCCESS) {
                textureStatus = "Failed to create Vulkan image";
                return false;
            }

            const VkImageViewCreateInfo viewInfo = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                .image = texture.image,
                .viewType = VK_IMAGE_VIEW_TYPE_2D,
                .format = VK_FORMAT_R8G8B8A8_SRGB,
                .subresourceRange = {
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .baseMipLevel = 0,
                    .levelCount = 1,
                    .baseArrayLayer = 0,
                    .layerCount = 1,
                },
            };

            if (vkCreateImageView(context.device, &viewInfo, nullptr, &texture.view) != VK_SUCCESS) {
                destroyTexture(texture);
                textureStatus = "Failed to create Vulkan image view";
                return false;
            }

            std::memcpy(stagingBuffer.mapped, pixels, byteSize);

            if (!beginTransfer()) {
                destroyTexture(texture);
                textureStatus = "Failed to begin transfer commands";
                return false;
            }

            VkImageMemoryBarrier toTransfer = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .srcAccessMask = 0,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = texture.image,
                .subresourceRange = viewInfo.subresourceRange,
            };

            vkCmdPipelineBarrier(transferCommandBuffer,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 0, nullptr, 0, nullptr, 1, &toTransfer);

            const VkBufferImageCopy region = {
                .bufferOffset = 0,
                .bufferRowLength = 0,
                .bufferImageHeight = 0,
                .imageSubresource = {
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .mipLevel = 0,
                    .baseArrayLayer = 0,
                    .layerCount = 1,
                },
                .imageOffset = {0, 0, 0},
                .imageExtent = {width, height, 1},
            };

            vkCmdCopyBufferToImage(transferCommandBuffer,
                stagingBuffer.buffer,
                texture.image,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1, &region);

            VkImageMemoryBarrier toShaderRead = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = texture.image,
                .subresourceRange = viewInfo.subresourceRange,
            };

            vkCmdPipelineBarrier(transferCommandBuffer,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                0, 0, nullptr, 0, nullptr, 1, &toShaderRead);

            if (!endTransfer()) {
                destroyTexture(texture);
                textureStatus = "Failed to submit transfer commands";
                return false;
            }

            textures.push_back(std::move(texture));
            return true;
        }

        void destroyTexture(Texture& texture) {
            if (texture.view != nullptr) {
                vkDestroyImageView(context.device, texture.view, nullptr);
                texture.view = nullptr;
            }
            if (texture.image != nullptr) {
                vmaDestroyImage(context.allocator, texture.image, texture.allocation);
                texture.image = nullptr;
                texture.allocation = nullptr;
            }
        }

        uint8_t toByte(float value) {
            return static_cast<uint8_t>(std::clamp(value, 0.0f, 1.0f) * 255.0f + 0.5f);
        }

        std::vector<uint8_t> makeCheckerPixels(uint32_t size) {
            std::vector<uint8_t> pixels(static_cast<size_t>(size) * size * 4);

            for (uint32_t y = 0; y < size; ++y) {
                for (uint32_t x = 0; x < size; ++x) {
                    const bool even = (((x / 32) + (y / 32)) % 2) == 0;
                    uint8_t* p = &pixels[(static_cast<size_t>(y) * size + x) * 4];
                    p[0] = even ? 240 : 40;
                    p[1] = even ? 200 : 60;
                    p[2] = even ? 80 : 120;
                    p[3] = 255;
                }
            }

            return pixels;
        }

        std::vector<uint8_t> makeRingsPixels(uint32_t size) {
            std::vector<uint8_t> pixels(static_cast<size_t>(size) * size * 4);

            for (uint32_t y = 0; y < size; ++y) {
                for (uint32_t x = 0; x < size; ++x) {
                    const float fx = (static_cast<float>(x) + 0.5f) / static_cast<float>(size) - 0.5f;
                    const float fy = (static_cast<float>(y) + 0.5f) / static_cast<float>(size) - 0.5f;
                    const float r = std::sqrt(fx * fx + fy * fy) * 8.0f;
                    const bool grid = (x % 64 < 2) || (y % 64 < 2);

                    uint8_t* p = &pixels[(static_cast<size_t>(y) * size + x) * 4];
                    p[0] = toByte(grid ? 1.0f : 0.5f + 0.5f * std::cos(2.0f * lab_math::PI * r));
                    p[1] = toByte(grid ? 1.0f : 0.5f + 0.5f * std::cos(2.0f * lab_math::PI * (r + 0.33f)));
                    p[2] = toByte(grid ? 1.0f : 0.5f + 0.5f * std::cos(2.0f * lab_math::PI * (r + 0.67f)));
                    p[3] = 255;
                }
            }

            return pixels;
        }

        bool createDefaultTextures() {
            const uint8_t black[4] = { 0, 0, 0, 255 };
            const uint8_t white[4] = { 255, 255, 255, 255 };

            if (!createTexture("Black 1x1 (service)", black, 1, 1)) {
                return false;
            }
            if (!createTexture("White 1x1", white, 1, 1)) {
                return false;
            }

            const std::vector<uint8_t> checker = makeCheckerPixels(256);
            const std::vector<uint8_t> rings = makeRingsPixels(256);

            if (!createTexture("Checker", checker.data(), 256, 256)) {
                return false;
            }
            if (!createTexture("Rings", rings.data(), 256, 256)) {
                return false;
            }

            static_assert(service_texture_count == 4, "keep service texture indices in sync");

            scanTextureFolder();
            return true;
        }

        bool createTorusMesh() {
            const unsigned int u_segments = 96;
            const unsigned int v_segments = 32;
            const unsigned int vertexCount = (u_segments + 1) * (v_segments + 1);
            const unsigned int indexCount = u_segments * v_segments * 6;

            std::vector<TorusVertex> vertices(vertexCount);
            std::vector<uint32_t> indices(indexCount);

            if (torus_generate(vertices.data(), indices.data(),
                u_segments, v_segments, 1.0f, 0.4f) != 0) {
                std::cerr << "Failed to generate torus geometry\n";
                return false;
            }

            std::vector<Vertex> gpuVertices(vertexCount);
            for (unsigned int i = 0; i < vertexCount; ++i) {
                std::memcpy(gpuVertices[i].position, vertices[i].position, sizeof(float) * 3);
                std::memcpy(gpuVertices[i].normal, vertices[i].normal, sizeof(float) * 3);
                std::memcpy(gpuVertices[i].uv, vertices[i].uv, sizeof(float) * 2);
            }

            const size_t vertexBytes = sizeof(Vertex) * gpuVertices.size();
            const size_t indexBytes = sizeof(uint32_t) * indices.size();

            if (!createDeviceBuffer(vertexBytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, torusMesh.vertexBuffer) ||
                !uploadToBuffer(torusMesh.vertexBuffer, gpuVertices.data(), vertexBytes)) {
                return false;
            }

            if (!createDeviceBuffer(indexBytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, torusMesh.indexBuffer) ||
                !uploadToBuffer(torusMesh.indexBuffer, indices.data(), indexBytes)) {
                return false;
            }

            torusMesh.indexCount = indexCount;
            return true;
        }

        bool createDescriptorLayouts() {
            const VkShaderStageFlags bothStages =
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

            const VkDescriptorSetLayoutBinding sceneBindings[2] = {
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
            };

            const VkDescriptorSetLayoutCreateInfo sceneLayoutInfo = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                .bindingCount = 2,
                .pBindings = sceneBindings,
            };

            if (vkCreateDescriptorSetLayout(context.device, &sceneLayoutInfo, nullptr,
                &sceneDescriptorSetLayout) != VK_SUCCESS) {
                std::cerr << "Failed to create scene descriptor set layout\n";
                return false;
            }

            const VkDescriptorSetLayoutBinding objectBinding = {
                .binding = 0,
                .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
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

            const VkDescriptorSetLayoutBinding materialBinding = {
                .binding = 0,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
            };

            const VkDescriptorSetLayoutCreateInfo materialLayoutInfo = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                .bindingCount = 1,
                .pBindings = &materialBinding,
            };

            if (vkCreateDescriptorSetLayout(context.device, &materialLayoutInfo, nullptr,
                &materialDescriptorSetLayout) != VK_SUCCESS) {
                std::cerr << "Failed to create material descriptor set layout\n";
                return false;
            }

            return true;
        }

        bool createDescriptorPoolAndSets() {
            VkPhysicalDeviceProperties properties{};
            vkGetPhysicalDeviceProperties(context.physical_device, &properties);

            const VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
            objectUniformStride = (sizeof(ObjectUniforms) + alignment - 1) & ~(alignment - 1);

            const VkDescriptorPoolSize poolSizes[4] = {
                {
                    .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                    .descriptorCount = 1,
                },
                {
                    .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                    .descriptorCount = 1,
                },
                {
                    .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    .descriptorCount = 1,
                },
                {
                    .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    .descriptorCount = torus_count,
                },
            };

            const VkDescriptorPoolCreateInfo poolInfo = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                .maxSets = 2 + torus_count,
                .poolSizeCount = 4,
                .pPoolSizes = poolSizes,
            };

            if (vkCreateDescriptorPool(context.device, &poolInfo, nullptr, &descriptorPool) != VK_SUCCESS) {
                std::cerr << "Failed to create application descriptor pool\n";
                return false;
            }

            if (!createHostBuffer(sizeof(SceneUniforms),
                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                sceneUniformBuffer)) {
                return false;
            }

            if (!createHostBuffer(sizeof(GpuPointLight) * max_point_lights,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                pointLightBuffer)) {
                return false;
            }

            if (!createHostBuffer(objectUniformStride * max_models,
                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                objectUniformBuffer)) {
                return false;
            }

            const VkDescriptorSetAllocateInfo sceneAllocateInfo = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                .descriptorPool = descriptorPool,
                .descriptorSetCount = 1,
                .pSetLayouts = &sceneDescriptorSetLayout,
            };

            if (vkAllocateDescriptorSets(context.device, &sceneAllocateInfo,
                &sceneDescriptorSet) != VK_SUCCESS) {
                std::cerr << "Failed to allocate scene descriptor set\n";
                return false;
            }

            const VkDescriptorSetAllocateInfo objectAllocateInfo = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                .descriptorPool = descriptorPool,
                .descriptorSetCount = 1,
                .pSetLayouts = &objectDescriptorSetLayout,
            };

            if (vkAllocateDescriptorSets(context.device, &objectAllocateInfo,
                &objectDescriptorSet) != VK_SUCCESS) {
                std::cerr << "Failed to allocate object descriptor set\n";
                return false;
            }

            const VkDescriptorBufferInfo sceneBufferInfo = {
                .buffer = sceneUniformBuffer.buffer,
                .offset = 0,
                .range = sizeof(SceneUniforms),
            };

            const VkDescriptorBufferInfo lightBufferInfo = {
                .buffer = pointLightBuffer.buffer,
                .offset = 0,
                .range = sizeof(GpuPointLight) * max_point_lights,
            };

            const VkWriteDescriptorSet sceneWrites[2] = {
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
                    .pBufferInfo = &lightBufferInfo,
                },
            };

            vkUpdateDescriptorSets(context.device, 2, sceneWrites, 0, nullptr);

            const VkDescriptorBufferInfo objectBufferInfo = {
                .buffer = objectUniformBuffer.buffer,
                .offset = 0,
                .range = sizeof(ObjectUniforms),
            };

            const VkWriteDescriptorSet objectWrite = {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = objectDescriptorSet,
                .dstBinding = 0,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                .pBufferInfo = &objectBufferInfo,
            };

            vkUpdateDescriptorSets(context.device, 1, &objectWrite, 0, nullptr);

            for (uint32_t i = 0; i < torus_count; ++i) {
                const VkDescriptorSetAllocateInfo materialAllocateInfo = {
                    .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                    .descriptorPool = descriptorPool,
                    .descriptorSetCount = 1,
                    .pSetLayouts = &materialDescriptorSetLayout,
                };

                if (vkAllocateDescriptorSets(context.device, &materialAllocateInfo,
                    &tori[i].materialDescriptorSet) != VK_SUCCESS) {
                    std::cerr << "Failed to allocate material descriptor set\n";
                    return false;
                }
            }

            return true;
        }

        void updateMaterialDescriptor(Torus& torus) {
            if (textures.empty()) return;
            const int index = std::clamp(torus.albedoTexture, 0, static_cast<int>(textures.size()) - 1);

            const VkDescriptorImageInfo imageInfo = {
                .sampler = textureSampler,
                .imageView = textures[index].view,
                .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            };

            const VkWriteDescriptorSet write = {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = torus.materialDescriptorSet,
                .dstBinding = 0,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                .pImageInfo = &imageInfo,
            };

            vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
            torus.materialDirty = false;
        }

        bool createPipeline() {
            if (!loadShaderModule(SHADER_DIR "/torus.vert.spv", torusVertexShader) ||
                !loadShaderModule(SHADER_DIR "/torus.frag.spv", torusFragmentShader)) {
                return false;
            }

            const VkPushConstantRange pushConstantRange = {
                .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
                .offset = 0,
                .size = sizeof(SamplingConstants),
            };

            const VkDescriptorSetLayout setLayouts[3] = {
                sceneDescriptorSetLayout,
                objectDescriptorSetLayout,
                materialDescriptorSetLayout,
            };

            const VkPipelineLayoutCreateInfo layoutInfo = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                .setLayoutCount = 3,
                .pSetLayouts = setLayouts,
                .pushConstantRangeCount = 1,
                .pPushConstantRanges = &pushConstantRange,
            };

            if (vkCreatePipelineLayout(context.device, &layoutInfo, nullptr, &pipelineLayout) != VK_SUCCESS) {
                std::cerr << "Failed to create pipeline layout\n";
                return false;
            }

            const VkPipelineShaderStageCreateInfo stages[2] = {
                {
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    .stage = VK_SHADER_STAGE_VERTEX_BIT,
                    .module = torusVertexShader,
                    .pName = "main",
                },
                {
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
                    .module = torusFragmentShader,
                    .pName = "main",
                },
            };

            const VkVertexInputBindingDescription binding = {
                .binding = 0,
                .stride = sizeof(Vertex),
                .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
            };

            const VkVertexInputAttributeDescription attributes[3] = {
                {
                    .location = 0,
                    .binding = 0,
                    .format = VK_FORMAT_R32G32B32_SFLOAT,
                    .offset = offsetof(Vertex, position),
                },
                {
                    .location = 1,
                    .binding = 0,
                    .format = VK_FORMAT_R32G32B32_SFLOAT,
                    .offset = offsetof(Vertex, normal),
                },
                {
                    .location = 2,
                    .binding = 0,
                    .format = VK_FORMAT_R32G32_SFLOAT,
                    .offset = offsetof(Vertex, uv),
                },
            };

            const VkPipelineVertexInputStateCreateInfo vertexInput = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
                .vertexBindingDescriptionCount = 1,
                .pVertexBindingDescriptions = &binding,
                .vertexAttributeDescriptionCount = 3,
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

            const VkPipelineRasterizationStateCreateInfo rasterizer = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                .polygonMode = VK_POLYGON_MODE_FILL,
                .cullMode = VK_CULL_MODE_BACK_BIT,
                .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
                .lineWidth = 1.0f,
            };

            const VkPipelineMultisampleStateCreateInfo multisampling = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
            };

            const VkPipelineDepthStencilStateCreateInfo depthStencil = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
                .depthTestEnable = VK_TRUE,
                .depthWriteEnable = VK_TRUE,
                .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
            };

            const VkPipelineColorBlendAttachmentState blendAttachment = {
                .blendEnable = VK_FALSE,
                .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
            };

            const VkPipelineColorBlendStateCreateInfo colorBlending = {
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
                .pRasterizationState = &rasterizer,
                .pMultisampleState = &multisampling,
                .pDepthStencilState = &depthStencil,
                .pColorBlendState = &colorBlending,
                .pDynamicState = &dynamicState,
                .layout = pipelineLayout,
                .renderPass = context.render_pass,
                .subpass = 0,
            };

            if (vkCreateGraphicsPipelines(context.device, nullptr, 1, &pipelineInfo,
                nullptr, &fillPipeline) != VK_SUCCESS) {
                std::cerr << "Failed to create graphics pipeline\n";
                return false;
            }

            return true;
        }

        void drawUserInterface() {
            ImGui::Begin("Scene");
            ImGui::ColorEdit3("Ambient color", ambientColor);
            ImGui::SliderFloat("Ambient intensity", &ambientIntensity, 0.0f, 1.0f);
            ImGui::Separator();
            ImGui::ColorEdit3("Light color", directionalColor);
            ImGui::SliderFloat("Light intensity", &directionalIntensity, 0.0f, 4.0f);
            ImGui::SliderFloat("Light yaw", &directionalYawDegrees, -180.0f, 180.0f);
            ImGui::SliderFloat("Light pitch", &directionalPitchDegrees, -89.0f, 89.0f);
            ImGui::Separator();
            ImGui::SliderFloat("Fov", &perspectiveFovDegrees, 20.0f, 100.0f);
            ImGui::Checkbox("Animate", &animationPlaying);
            ImGui::SliderFloat("Anim speed", &animationSpeed, 0.0f, 4.0f);
            ImGui::End();

            ImGui::Begin("Camera");
            ImGui::Text("Drag with left mouse button to orbit");
            ImGui::SliderFloat("Yaw", &cameraYawDegrees, -180.0f, 180.0f);
            ImGui::SliderFloat("Pitch", &cameraPitchDegrees, -89.0f, 89.0f);
            ImGui::SliderFloat("Distance", &cameraDistance, 2.0f, 20.0f);
            ImGui::End();

            ImGui::Begin("Textures");
            ImGui::Text("Source (locked): %s",
                textureRoot.empty() ? "<textures/ not found>" : textureRoot.string().c_str());
            ImGui::TextWrapped("Only PNG files inside textures/ are loaded, subfolders included. "
                "Drop a file there and press Rescan.");
            if (ImGui::Button("Rescan textures/")) {
                reloadDiskTextures();
            }
            ImGui::Text("Service: %d, from disk: %d",
                service_texture_count,
                static_cast<int>(textures.size()) - service_texture_count);
            ImGui::Separator();
            for (const std::string& line : textureLog) {
                ImGui::TextWrapped("%s", line.c_str());
            }
            if (!textureStatus.empty() && textureLog.empty()) {
                ImGui::TextWrapped("%s", textureStatus.c_str());
            }
            ImGui::End();

            for (uint32_t i = 0; i < torus_count; ++i) {
                Torus& torus = tori[i];

                ImGui::Begin(torus.name);

                std::vector<const char*> names;
                names.reserve(textures.size());
                for (const Texture& texture : textures) {
                    names.push_back(texture.name.c_str());
                }

                if (ImGui::Combo("Albedo texture", &torus.albedoTexture, names.data(),
                    static_cast<int>(names.size()))) {
                    torus.materialDirty = true;
                }
                ImGui::ColorEdit3("Albedo tint", torus.albedoColor);
                ImGui::ColorEdit3("Specular", torus.specularColor);
                ImGui::SliderFloat("Shininess", &torus.shininess, 2.0f, 256.0f);
                ImGui::Checkbox("Animate rotation", &torus.animate);
                ImGui::SliderFloat("Anim multiplier", &torus.animationMultiplier, 0.0f, 4.0f);

                ImGui::Separator();
                ImGui::Combo("Sampling mode", &torus.samplingMode,
                    samplingModeNames, samplingModeCount);
                ImGui::SliderFloat("Strength", &torus.samplingStrength, 0.0f, 2.0f);
                ImGui::SliderFloat("Speed", &torus.samplingSpeed, 0.0f, 4.0f);
                ImGui::ColorEdit3("Tint", torus.samplingTint);
                ImGui::SliderFloat("Tint amount", &torus.samplingTintAmount, 0.0f, 1.0f);

                ImGui::End();
            }
        }

    } // namespace

    bool initialize() {

        if (!createTransferResources()) {
            return false;
        }
        if (!createTextureSampler()) {
            return false;
        }
        if (!createDefaultTextures()) {
            return false;
        }
        if (!createDescriptorLayouts()) {
            return false;
        }

        tori[0].name = "Torus 1";
        tori[0].position = { -2.4f, 0.0f, 0.0f };
        tori[0].albedoTexture = texture_checker;
        tori[0].samplingMode = 1;

        //tori[1].name = "Torus 2";
        //tori[1].position = { 0.0f, 0.0f, 0.0f };
        //tori[1].albedoTexture = texture_rings;
        //tori[1].animationMultiplier = 0.6f;

        //tori[2].name = "Torus 3";
        //tori[2].position = { 2.4f, 0.0f, 0.0f };
        //tori[2].albedoTexture = texture_white;
        //tori[2].albedoColor[0] = 0.9f;
        //tori[2].albedoColor[1] = 0.5f;
        //tori[2].albedoColor[2] = 0.2f;
        //tori[2].animationMultiplier = 1.6f;

        if (!createDescriptorPoolAndSets()) {
            return false;
        }

        for (uint32_t i = 0; i < torus_count; ++i) {
            updateMaterialDescriptor(tori[i]);
        }

        if (!createTorusMesh()) {
            return false;
        }
        if (!createPipeline()) {
            return false;
        }

        GpuPointLight light{};
        light.position[0] = 3.0f;
        light.position[1] = 2.0f;
        light.position[2] = 0.0f;
        light.intensity = 10.0f;
        light.color[0] = 1.0f;
        light.color[1] = 1.0f;
        light.color[2] = 1.0f;
        pointLights.push_back(light);

        return true;
    }

    void shutdown() {
        vkDeviceWaitIdle(context.device);

        if (fillPipeline != nullptr) {
            vkDestroyPipeline(context.device, fillPipeline, nullptr);
            fillPipeline = nullptr;
        }
        if (pipelineLayout != nullptr) {
            vkDestroyPipelineLayout(context.device, pipelineLayout, nullptr);
            pipelineLayout = nullptr;
        }
        if (torusVertexShader != nullptr) {
            vkDestroyShaderModule(context.device, torusVertexShader, nullptr);
            torusVertexShader = nullptr;
        }
        if (torusFragmentShader != nullptr) {
            vkDestroyShaderModule(context.device, torusFragmentShader, nullptr);
            torusFragmentShader = nullptr;
        }

        destroyBuffer(torusMesh.indexBuffer);
        destroyBuffer(torusMesh.vertexBuffer);

        for (Texture& texture : textures) {
            destroyTexture(texture);
        }
        textures.clear();

        if (textureSampler != nullptr) {
            vkDestroySampler(context.device, textureSampler, nullptr);
            textureSampler = nullptr;
        }

        destroyBuffer(objectUniformBuffer);
        destroyBuffer(pointLightBuffer);
        destroyBuffer(sceneUniformBuffer);

        if (descriptorPool != nullptr) {
            vkDestroyDescriptorPool(context.device, descriptorPool, nullptr);
            descriptorPool = nullptr;
        }
        if (materialDescriptorSetLayout != nullptr) {
            vkDestroyDescriptorSetLayout(context.device, materialDescriptorSetLayout, nullptr);
            materialDescriptorSetLayout = nullptr;
        }
        if (objectDescriptorSetLayout != nullptr) {
            vkDestroyDescriptorSetLayout(context.device, objectDescriptorSetLayout, nullptr);
            objectDescriptorSetLayout = nullptr;
        }
        if (sceneDescriptorSetLayout != nullptr) {
            vkDestroyDescriptorSetLayout(context.device, sceneDescriptorSetLayout, nullptr);
            sceneDescriptorSetLayout = nullptr;
        }

        destroyBuffer(stagingBuffer);

        if (transferFence != nullptr) {
            vkDestroyFence(context.device, transferFence, nullptr);
            transferFence = nullptr;
        }
        if (transferCommandBuffer != nullptr) {
            vkFreeCommandBuffers(context.device, transferCommandPool, 1, &transferCommandBuffer);
            transferCommandBuffer = nullptr;
        }
        if (transferCommandPool != nullptr) {
            vkDestroyCommandPool(context.device, transferCommandPool, nullptr);
            transferCommandPool = nullptr;
        }
    }

    void update(double time) {
        const float dt = static_cast<float>(time - previousWallTime);
        previousWallTime = time;

        if (animationPlaying) {
            animationTime += static_cast<double>(dt) * animationSpeed;
        }
        const float t = static_cast<float>(animationTime);

        ImGuiIO& io = ImGui::GetIO();
        if (!io.WantCaptureMouse && ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
            cameraYawDegrees -= io.MouseDelta.x * 0.3f;
            cameraPitchDegrees = std::clamp(cameraPitchDegrees - io.MouseDelta.y * 0.3f,
                -89.0f, 89.0f);
        }

        drawUserInterface();

        if (textures.empty()) {
            return;
        }

        const float aspect = static_cast<float>(context.swapchain_extent.width) /
            static_cast<float>(context.swapchain_extent.height);
        const Mat4 projection = lab_math::perspective(
            lab_math::radians(perspectiveFovDegrees), aspect, nearPlane, farPlane);

        const Vec3 cameraDirection = lab_math::directionFromYawPitch(
            lab_math::radians(cameraYawDegrees), lab_math::radians(cameraPitchDegrees));
        const Vec3 cameraPosition = lab_math::sub(
            orbitCenter, lab_math::scale(cameraDirection, cameraDistance));
        const Mat4 view = lab_math::viewMatrix(cameraPosition,
            lab_math::radians(cameraYawDegrees),
            lab_math::radians(cameraPitchDegrees),
            0.0f);

        SceneUniforms scene{};
        lab_math::toColumnMajor(lab_math::multiply(projection, view), scene.viewProjection);
        scene.cameraPosition[0] = cameraPosition.x;
        scene.cameraPosition[1] = cameraPosition.y;
        scene.cameraPosition[2] = cameraPosition.z;

        const Vec3 lightDirection = lab_math::directionFromYawPitch(
            lab_math::radians(directionalYawDegrees), lab_math::radians(directionalPitchDegrees));
        scene.directionalDirection[0] = lightDirection.x;
        scene.directionalDirection[1] = lightDirection.y;
        scene.directionalDirection[2] = lightDirection.z;
        scene.directionalColor[0] = directionalColor[0] * directionalIntensity;
        scene.directionalColor[1] = directionalColor[1] * directionalIntensity;
        scene.directionalColor[2] = directionalColor[2] * directionalIntensity;
        scene.ambientLight[0] = ambientColor[0] * ambientIntensity;
        scene.ambientLight[1] = ambientColor[1] * ambientIntensity;
        scene.ambientLight[2] = ambientColor[2] * ambientIntensity;
        scene.pointLightCount = static_cast<uint32_t>(pointLights.size());

        std::memcpy(sceneUniformBuffer.mapped, &scene, sizeof(scene));

        if (!pointLights.empty()) {
            GpuPointLight& light = pointLights[0];
            light.position[0] = orbitCenter.x + markerOrbitRadius * std::cos(t * lightOrbitSpeed);
            light.position[1] = 2.0f;
            light.position[2] = orbitCenter.z + markerOrbitRadius * std::sin(t * lightOrbitSpeed);

            std::vector<GpuPointLight> gpuLights(max_point_lights);
            for (size_t i = 0; i < pointLights.size(); ++i) {
                gpuLights[i] = pointLights[i];
            }
            std::memcpy(pointLightBuffer.mapped, gpuLights.data(),
                sizeof(GpuPointLight) * max_point_lights);
        }

        for (uint32_t i = 0; i < torus_count; ++i) {
            Torus& torus = tori[i];

            if (torus.animate && animationPlaying) {
                torus.rotationDegrees.y += 25.0f * torus.animationMultiplier * dt * animationSpeed;
            }

            const Mat4 rotation = lab_math::multiply(
                lab_math::rotateY(lab_math::radians(torus.rotationDegrees.y)),
                lab_math::rotateX(lab_math::radians(45.0f)));
            torus.modelMatrix = lab_math::multiply(
                lab_math::translate(torus.position),
                lab_math::multiply(rotation, lab_math::scaleMatrix(torus.scale)));

            ObjectUniforms object{};
            lab_math::toColumnMajor(torus.modelMatrix, object.model);
            object.albedo[0] = torus.albedoColor[0];
            object.albedo[1] = torus.albedoColor[1];
            object.albedo[2] = torus.albedoColor[2];
            object.specular[0] = torus.specularColor[0];
            object.specular[1] = torus.specularColor[1];
            object.specular[2] = torus.specularColor[2];
            object.shininess = torus.shininess;

            uint8_t* destination = static_cast<uint8_t*>(objectUniformBuffer.mapped) +
                i * objectUniformStride;
            std::memcpy(destination, &object, sizeof(object));

            if (torus.materialDirty) {
                updateMaterialDescriptor(torus);
            }
        }
    }

    void render(const graphics::internal::FrameData& fd) {
        VkCommandBuffer commandBuffer = fd.command_buffer;

        // 1. Сбрасываем и начинаем запись в командный буфер
        vkResetCommandBuffer(commandBuffer, 0);

        const VkCommandBufferBeginInfo beginInfo = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        if (vkBeginCommandBuffer(commandBuffer, &beginInfo) != VK_SUCCESS) {
            std::cerr << "Failed to begin command buffer\n";
            return;
        }

        // 2. Настраиваем очистку (цвет + глубина, так как в render_pass 2 аттачмента)
        const VkClearValue clearValues[2] = {
            {.color = {{0.02f, 0.02f, 0.04f, 1.0f}} },
            {.depthStencil = { 1.0f, 0 } },
        };

        const VkRenderPassBeginInfo passBegin = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = context.render_pass,
            .framebuffer = fd.framebuffer,
            .renderArea = {
                .offset = {0, 0},
                .extent = context.swapchain_extent,
            },
            .clearValueCount = 2,
            .pClearValues = clearValues,
        };

        vkCmdBeginRenderPass(commandBuffer, &passBegin, VK_SUBPASS_CONTENTS_INLINE);

        const VkViewport viewport = {
            .x = 0.0f,
            .y = 0.0f,
            .width = static_cast<float>(context.swapchain_extent.width),
            .height = static_cast<float>(context.swapchain_extent.height),
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
        };
        const VkRect2D scissor = {
            .offset = {0, 0},
            .extent = context.swapchain_extent,
        };

        vkCmdSetViewport(commandBuffer, 0, 1, &viewport);
        vkCmdSetScissor(commandBuffer, 0, 1, &scissor);

        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, fillPipeline);

        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
            pipelineLayout, 0, 1, &sceneDescriptorSet, 0, nullptr);

        const VkDeviceSize zeroOffset = 0;
        vkCmdBindVertexBuffers(commandBuffer, 0, 1, &torusMesh.vertexBuffer.buffer, &zeroOffset);
        vkCmdBindIndexBuffer(commandBuffer, torusMesh.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);

        for (uint32_t i = 0; i < torus_count; ++i) {
            Torus& torus = tori[i];

            const uint32_t dynamicOffset = static_cast<uint32_t>(i * objectUniformStride);
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                pipelineLayout, 1, 1, &objectDescriptorSet,
                1, &dynamicOffset);

            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                pipelineLayout, 2, 1, &torus.materialDescriptorSet,
                0, nullptr);

            SamplingConstants sampling = {};
            sampling.mode = torus.samplingMode;
            sampling.time = static_cast<float>(animationTime);
            sampling.strength = torus.samplingStrength;
            sampling.speed = torus.samplingSpeed;
            sampling.tint[0] = torus.samplingTint[0];
            sampling.tint[1] = torus.samplingTint[1];
            sampling.tint[2] = torus.samplingTint[2];
            sampling.tintAmount = torus.samplingTintAmount;

            vkCmdPushConstants(commandBuffer, pipelineLayout,
                VK_SHADER_STAGE_FRAGMENT_BIT,
                0, sizeof(sampling), &sampling);

            vkCmdDrawIndexed(commandBuffer, torusMesh.indexCount, 1, 0, 0, 0);
        }

        vkCmdEndRenderPass(commandBuffer);

        // 3. Завершаем запись команд
        vkEndCommandBuffer(commandBuffer);
    }

} // namespace application