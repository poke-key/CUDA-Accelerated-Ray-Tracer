// OPTIMIZED CUDA RAY TRACER

#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <functional>

#include <SDL.h>

#define TINYOBJLOADER_IMPLEMENTATION
#include "tiny_obj_loader.h"

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#define CUDA_CHECK(call)                                                      \
    do                                                                        \
    {                                                                         \
        cudaError_t err = call;                                               \
        if (err != cudaSuccess)                                               \
        {                                                                     \
            fprintf(stderr, "CUDA error at %s:%d code=%d(%s) \"%s\"\n",       \
                    __FILE__, __LINE__, err, cudaGetErrorString(err), #call); \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

// Constant memory for matrices
__constant__ float c_rotation_matrix[16];
__constant__ float c_view_matrix[16];
__constant__ float c_proj_matrix[16];

// Ray tracing constants
__constant__ float c_camera_pos[3];
__constant__ float c_camera_forward[3];
__constant__ float c_camera_right[3];
__constant__ float c_camera_up[3];
__constant__ float c_camera_fov;
__constant__ float c_camera_aspect;

struct vec3
{
    float x, y, z;
    __host__ __device__ vec3() : x(0), y(0), z(0) {}
    __host__ __device__ vec3(float xx, float yy, float zz) : x(xx), y(yy), z(zz) {}

    __host__ __device__ vec3 operator+(const vec3 &other) const { return vec3(x + other.x, y + other.y, z + other.z); }
    __host__ __device__ vec3 operator-(const vec3 &other) const { return vec3(x - other.x, y - other.y, z - other.z); }
    __host__ __device__ vec3 operator*(float t) const { return vec3(x * t, y * t, z * t); }
    __host__ __device__ float dot(const vec3 &other) const { return x * other.x + y * other.y + z * other.z; }
    __host__ __device__ vec3 cross(const vec3 &other) const { 
        return vec3(y * other.z - z * other.y, z * other.x - x * other.z, x * other.y - y * other.x); 
    }
    __host__ __device__ float length() const { return sqrtf(x * x + y * y + z * z); }
    __host__ __device__ vec3 normalize() const
    {
        float l = length();
        return l > 0 ? *this * (1.0f / l) : vec3();
    }
};

struct Ray
{
    vec3 origin;
    vec3 direction;
    
    __host__ __device__ Ray() {}
    __host__ __device__ Ray(const vec3& o, const vec3& d) : origin(o), direction(d) {}
    __host__ __device__ vec3 at(float t) const { return origin + direction * t; }
};

struct HitInfo
{
    bool hit;
    float t;
    vec3 point;
    vec3 normal;
    int triangle_id;
    
    __host__ __device__ HitInfo() : hit(false), t(FLT_MAX), triangle_id(-1) {}
};

struct Triangle
{
    vec3 v[3];
    vec3 normal;
    
    __host__ __device__ Triangle(const vec3 &a = vec3(), const vec3 &b = vec3(), const vec3 &c = vec3())
    {
        v[0] = a;
        v[1] = b;
        v[2] = c;
        // Calculate normal
        vec3 edge1 = b - a;
        vec3 edge2 = c - a;
        normal = edge1.cross(edge2).normalize();
    }
};

struct Camera
{
    vec3 position;
    vec3 target;
    vec3 up;
    float fov;
    float aspect;
    float near_plane;
    float far_plane;

    Camera(int width, int height)
        : position(0, 0, 2), target(0, 0, 0), up(0, 1, 0),
          fov(60.0f), aspect(float(width) / height), near_plane(0.1f), far_plane(1000.0f) {}
};

std::vector<Triangle> triangles;
std::vector<Triangle> original_triangles;  // Keep original data unchanged
vec3 model_center;
float model_scale = 1.0f;
Camera camera(800, 600);

// Rotation angles
float rotation_x = 0.0f;
float rotation_y = 0.0f;

// Persistent device memory pointers
vec3 *d_in_vertices = nullptr;
vec3 *d_out_vertices = nullptr;
Triangle *d_triangles = nullptr;
uint32_t *d_pixels = nullptr;
size_t current_allocated = 0;

// Rendering mode
bool ray_tracing_mode = false;

// Matrix operations
__host__ __device__ vec3 matrix_multiply(const float matrix[16], const vec3 &v)
{
    float x = matrix[0] * v.x + matrix[4] * v.y + matrix[8] * v.z + matrix[12];
    float y = matrix[1] * v.x + matrix[5] * v.y + matrix[9] * v.z + matrix[13];
    float z = matrix[2] * v.x + matrix[6] * v.y + matrix[10] * v.z + matrix[14];
    float w = matrix[3] * v.x + matrix[7] * v.y + matrix[11] * v.z + matrix[15];

    if (w != 0.0f)
    {
        x /= w;
        y /= w;
        z /= w;
    }

    return vec3(x, y, z);
}

// Ray-triangle intersection using Möller-Trumbore algorithm
__device__ bool ray_triangle_intersect(const Ray& ray, const Triangle& tri, float& t, vec3& hit_point, vec3& normal)
{
    const float EPSILON = 0.0000001f;
    
    vec3 edge1 = tri.v[1] - tri.v[0];
    vec3 edge2 = tri.v[2] - tri.v[0];
    vec3 h = ray.direction.cross(edge2);
    float a = edge1.dot(h);
    
    if (a > -EPSILON && a < EPSILON)
        return false; // Ray is parallel to triangle
    
    float f = 1.0f / a;
    vec3 s = ray.origin - tri.v[0];
    float u = f * s.dot(h);
    
    if (u < 0.0f || u > 1.0f)
        return false;
    
    vec3 q = s.cross(edge1);
    float v = f * ray.direction.dot(q);
    
    if (v < 0.0f || u + v > 1.0f)
        return false;
    
    t = f * edge2.dot(q);
    
    if (t > EPSILON) // Ray intersection
    {
        hit_point = ray.at(t);
        normal = tri.normal;
        return true;
    }
    
    return false; // Line intersection but not ray intersection
}

// CUDA kernel for ray generation and tracing
__global__ void ray_trace_kernel(uint32_t* pixels, int width, int height, 
                                const Triangle* triangles, int num_triangles)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height) return;
    
    // Generate primary ray
    float u = (2.0f * (x + 0.5f) / width - 1.0f) * c_camera_aspect;
    float v = 1.0f - 2.0f * (y + 0.5f) / height;
    
    float fov_scale = tanf(c_camera_fov * 0.5f * M_PI / 180.0f);
    u *= fov_scale;
    v *= fov_scale;
    
    vec3 camera_pos(c_camera_pos[0], c_camera_pos[1], c_camera_pos[2]);
    vec3 camera_forward(c_camera_forward[0], c_camera_forward[1], c_camera_forward[2]);
    vec3 camera_right(c_camera_right[0], c_camera_right[1], c_camera_right[2]);
    vec3 camera_up(c_camera_up[0], c_camera_up[1], c_camera_up[2]);
    
    vec3 ray_dir = (camera_forward + camera_right * u + camera_up * v).normalize();
    Ray ray(camera_pos, ray_dir);
    
    // Test intersections with all triangles
    HitInfo closest_hit;
    for (int i = 0; i < num_triangles; i++)
    {
        float t;
        vec3 hit_point, normal;
        
        if (ray_triangle_intersect(ray, triangles[i], t, hit_point, normal))
        {
            if (t < closest_hit.t)
            {
                closest_hit.hit = true;
                closest_hit.t = t;
                closest_hit.point = hit_point;
                closest_hit.normal = normal;
                closest_hit.triangle_id = i;
            }
        }
    }
    
    // Simple shading
    uint32_t color = 0xFF000000; // Black background
    if (closest_hit.hit)
    {
        // Simple diffuse lighting
        vec3 light_dir = vec3(0.0f, 1.0f, 1.0f).normalize();
        float ndotl = fmaxf(0.0f, closest_hit.normal.dot(light_dir));
        
        // Add some ambient lighting
        float ambient = 0.2f;
        float diffuse = ndotl * 0.8f;
        float intensity = fminf(1.0f, ambient + diffuse);
        
        // Color based on triangle ID for variety
        float r = 0.5f + 0.5f * sinf(closest_hit.triangle_id * 0.1f);
        float g = 0.5f + 0.5f * sinf(closest_hit.triangle_id * 0.2f + 2.0f);
        float b = 0.5f + 0.5f * sinf(closest_hit.triangle_id * 0.15f + 4.0f);
        
        int red = (int)(r * intensity * 255);
        int green = (int)(g * intensity * 255);
        int blue = (int)(b * intensity * 255);
        
        color = 0xFF000000 | (red << 16) | (green << 8) | blue;
    }
    
    pixels[y * width + x] = color;
}

void update_transformation_matrices()
{
    // Create rotation matrix
    float cx = cosf(rotation_x), sx = sinf(rotation_x);
    float cy = cosf(rotation_y), sy = sinf(rotation_y);

    float rotation_matrix[16] = {
        cy, 0, sy, 0,
        sx * sy, cx, -sx * cy, 0,
        -cx * sy, sx, cx * cy, 0,
        0, 0, 0, 1};

    CUDA_CHECK(cudaMemcpyToSymbol(c_rotation_matrix, rotation_matrix, sizeof(rotation_matrix)));

    // Create view matrix
    vec3 forward = (camera.target - camera.position).normalize();
    vec3 right = vec3(forward.y * camera.up.z - forward.z * camera.up.y,
                      forward.z * camera.up.x - forward.x * camera.up.z,
                      forward.x * camera.up.y - forward.y * camera.up.x)
                     .normalize();
    vec3 up = vec3(right.y * forward.z - right.z * forward.y,
                   right.z * forward.x - right.x * forward.z,
                   right.x * forward.y - right.y * forward.x);

    float view_matrix[16] = {
        right.x, right.y, right.z, -(right.x * camera.position.x + right.y * camera.position.y + right.z * camera.position.z),
        up.x, up.y, up.z, -(up.x * camera.position.x + up.y * camera.position.y + up.z * camera.position.z),
        -forward.x, -forward.y, -forward.z, (forward.x * camera.position.x + forward.y * camera.position.y + forward.z * camera.position.z),
        0, 0, 0, 1};

    CUDA_CHECK(cudaMemcpyToSymbol(c_view_matrix, view_matrix, sizeof(view_matrix)));

    // Create projection matrix
    float f = 1.0f / tanf(camera.fov * 0.5f * (float)M_PI / 180.0f);
    float range = camera.far_plane - camera.near_plane;

    float proj_matrix[16] = {
        f / camera.aspect, 0, 0, 0,
        0, f, 0, 0,
        0, 0, -(camera.far_plane + camera.near_plane) / range, -2 * camera.far_plane * camera.near_plane / range,
        0, 0, -1, 0};

    CUDA_CHECK(cudaMemcpyToSymbol(c_proj_matrix, proj_matrix, sizeof(proj_matrix)));
    
    // Update camera constants for ray tracing
    float cam_pos[3] = {camera.position.x, camera.position.y, camera.position.z};
    float cam_forward[3] = {forward.x, forward.y, forward.z};
    float cam_right[3] = {right.x, right.y, right.z};
    float cam_up[3] = {up.x, up.y, up.z};
    
    CUDA_CHECK(cudaMemcpyToSymbol(c_camera_pos, cam_pos, sizeof(cam_pos)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_camera_forward, cam_forward, sizeof(cam_forward)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_camera_right, cam_right, sizeof(cam_right)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_camera_up, cam_up, sizeof(cam_up)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_camera_fov, &camera.fov, sizeof(camera.fov)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_camera_aspect, &camera.aspect, sizeof(camera.aspect)));
}

void load_obj(const std::string &filename)
{
    tinyobj::attrib_t attrib;
    std::vector<tinyobj::shape_t> shapes;
    std::vector<tinyobj::material_t> materials;
    std::string warn, err;

    bool success = tinyobj::LoadObj(&attrib, &shapes, &materials, &warn, &err, filename.c_str());
    if (!warn.empty())
        std::cout << "WARN: " << warn << std::endl;
    if (!err.empty())
        std::cerr << "ERR: " << err << std::endl;
    if (!success)
        throw std::runtime_error("Failed to load OBJ file.");

    std::cout << "Loaded OBJ: " << filename << "\n";
    std::cout << "Vertices: " << (attrib.vertices.size() / 3) << "\n";
    std::cout << "Shapes:   " << shapes.size() << "\n";

    // Calculate bounding box
    vec3 min_bounds(FLT_MAX, FLT_MAX, FLT_MAX);
    vec3 max_bounds(-FLT_MAX, -FLT_MAX, -FLT_MAX);

    std::vector<vec3> all_vertices;
    for (size_t i = 0; i < attrib.vertices.size(); i += 3)
    {
        vec3 v(attrib.vertices[i], attrib.vertices[i + 1], attrib.vertices[i + 2]);
        all_vertices.push_back(v);

        min_bounds.x = fminf(min_bounds.x, v.x);
        min_bounds.y = fminf(min_bounds.y, v.y);
        min_bounds.z = fminf(min_bounds.z, v.z);

        max_bounds.x = fmaxf(max_bounds.x, v.x);
        max_bounds.y = fmaxf(max_bounds.y, v.y);
        max_bounds.z = fmaxf(max_bounds.z, v.z);
    }

    model_center = (min_bounds + max_bounds) * 0.5f;
    vec3 size = max_bounds - min_bounds;
    model_scale = 1.0f / fmaxf(fmaxf(size.x, size.y), size.z);

    std::cout << "Model bounds: (" << min_bounds.x << "," << min_bounds.y << "," << min_bounds.z << ") to ("
              << max_bounds.x << "," << max_bounds.y << "," << max_bounds.z << ")\n";
    std::cout << "Model center: (" << model_center.x << "," << model_center.y << "," << model_center.z << ")\n";
    std::cout << "Model scale: " << model_scale << "\n";

    // Extract triangles
    triangles.clear();
    original_triangles.clear();
    for (const auto &shape : shapes)
    {
        for (size_t f = 0; f < shape.mesh.indices.size(); f += 3)
        {
            vec3 vertices[3];
            bool valid_triangle = true;

            for (int i = 0; i < 3; i++)
            {
                int vi = shape.mesh.indices[f + i].vertex_index;
                if (vi < 0 || vi >= (int)all_vertices.size())
                {
                    valid_triangle = false;
                    break;
                }

                vertices[i] = (all_vertices[vi] - model_center) * model_scale;
            }

            if (valid_triangle)
            {
                Triangle tri(vertices[0], vertices[1], vertices[2]);
                triangles.push_back(tri);
                original_triangles.push_back(tri);  // Keep original copy
            }
        }
    }

    std::cout << "Extracted " << triangles.size() << " triangles.\n";
    if (!triangles.empty())
    {
        std::cout << "First triangle vertices:\n";
        std::cout << "v0: " << triangles[0].v[0].x << ", " << triangles[0].v[0].y << ", " << triangles[0].v[0].z << "\n";
        std::cout << "v1: " << triangles[0].v[1].x << ", " << triangles[0].v[1].y << ", " << triangles[0].v[1].z << "\n";
        std::cout << "v2: " << triangles[0].v[2].x << ", " << triangles[0].v[2].y << ", " << triangles[0].v[2].z << "\n";
    }
}

void draw_line(std::vector<uint32_t> &pixels, int width, int height,
               int x0, int y0, int x1, int y1, uint32_t color)
{
    bool steep = abs(y1 - y0) > abs(x1 - x0);
    if (steep)
    {
        std::swap(x0, y0);
        std::swap(x1, y1);
    }
    if (x0 > x1)
    {
        std::swap(x0, x1);
        std::swap(y0, y1);
    }

    int dx = x1 - x0;
    int dy = abs(y1 - y0);
    int error = dx / 2;
    int ystep = (y0 < y1) ? 1 : -1;
    int y = y0;

    for (int x = x0; x <= x1; x++)
    {
        if (steep)
        {
            if (y >= 0 && y < width && x >= 0 && x < height)
            {
                pixels[x * width + y] = color;
            }
        }
        else
        {
            if (x >= 0 && x < width && y >= 0 && y < height)
            {
                pixels[y * width + x] = color;
            }
        }
        error -= dy;
        if (error < 0)
        {
            y += ystep;
            error += dx;
        }
    }
}

__global__ void transform_vertices_kernel(
    const vec3 *in_vertices,
    vec3 *out_vertices,
    int num_vertices)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vertices)
        return;

    vec3 v = in_vertices[idx];

    // Apply transformations using constant memory matrices
    vec3 rotated = matrix_multiply(c_rotation_matrix, v);
    vec3 view_pos = matrix_multiply(c_view_matrix, rotated);
    vec3 clip_pos = matrix_multiply(c_proj_matrix, view_pos);

    out_vertices[idx] = clip_pos;
}

void apply_rotation_to_triangles()
{
    // Apply rotation to triangles for ray tracing
    float cx = cosf(rotation_x), sx = sinf(rotation_x);
    float cy = cosf(rotation_y), sy = sinf(rotation_y);

    float rotation_matrix[16] = {
        cy, 0, sy, 0,
        sx * sy, cx, -sx * cy, 0,
        -cx * sy, sx, cx * cy, 0,
        0, 0, 0, 1};

    // Reset triangles to original and apply rotation
    triangles = original_triangles;  // Start from original
    
    for (auto& tri : triangles)
    {
        for (int i = 0; i < 3; i++)
        {
            tri.v[i] = matrix_multiply(rotation_matrix, tri.v[i]);
        }
        // Recalculate normal after rotation
        vec3 edge1 = tri.v[1] - tri.v[0];
        vec3 edge2 = tri.v[2] - tri.v[0];
        tri.normal = edge1.cross(edge2).normalize();
    }
}

void render_ray_traced(std::vector<uint32_t> &pixels, int width, int height)
{
    // Apply current rotation to triangles (like the working version)
    apply_rotation_to_triangles();
    
    // Update camera constants
    update_transformation_matrices();
    
    // Allocate device memory for triangles if needed
    if (!d_triangles || current_allocated < triangles.size())
    {
        if (d_triangles)
            CUDA_CHECK(cudaFree(d_triangles));
        
        CUDA_CHECK(cudaMalloc(&d_triangles, triangles.size() * sizeof(Triangle)));
        current_allocated = triangles.size();
        std::cout << "Allocated GPU memory for " << triangles.size() << " triangles\n";
    }
    
    // Allocate device memory for pixels
    if (!d_pixels)
    {
        CUDA_CHECK(cudaMalloc(&d_pixels, width * height * sizeof(uint32_t)));
    }
    
    // Copy transformed triangles to device (like the working version)
    CUDA_CHECK(cudaMemcpy(d_triangles, triangles.data(), triangles.size() * sizeof(Triangle), cudaMemcpyHostToDevice));
    
    // Launch ray tracing kernel
    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x, (height + blockSize.y - 1) / blockSize.y);
    
    ray_trace_kernel<<<gridSize, blockSize>>>(d_pixels, width, height, d_triangles, triangles.size());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Check for kernel errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        printf("CUDA ray tracing error: %s\n", cudaGetErrorString(err));
    }
    
    // Copy result back to host
    CUDA_CHECK(cudaMemcpy(pixels.data(), d_pixels, width * height * sizeof(uint32_t), cudaMemcpyDeviceToHost));
}

void draw_wireframe(std::vector<uint32_t> &pixels, int width, int height)
{
    // Clear screen with black
    std::fill(pixels.begin(), pixels.end(), 0xFF000000);

    // Draw test pattern to verify rendering works
    for (int i = 0; i < width; i++)
    {
        pixels[i] = 0xFF00FF00;                        // Top green line
        pixels[(height - 1) * width + i] = 0xFFFF0000; // Bottom red line
    }
    for (int i = 0; i < height; i++)
    {
        pixels[i * width] = 0xFF0000FF;               // Left blue line
        pixels[i * width + (width - 1)] = 0xFFFFFF00; // Right yellow line
    }

    if (triangles.empty())
        return;

    // Update transformation matrices
    update_transformation_matrices();

    // Prepare vertex data
    std::vector<vec3> all_vertices;
    for (const auto &tri : triangles)
    {
        all_vertices.push_back(tri.v[0]);
        all_vertices.push_back(tri.v[1]);
        all_vertices.push_back(tri.v[2]);
    }

    int num_vertices = all_vertices.size();

    // Allocate device memory if needed
    if (num_vertices > current_allocated)
    {
        if (d_in_vertices)
            CUDA_CHECK(cudaFree(d_in_vertices));
        if (d_out_vertices)
            CUDA_CHECK(cudaFree(d_out_vertices));

        CUDA_CHECK(cudaMalloc(&d_in_vertices, num_vertices * sizeof(vec3)));
        CUDA_CHECK(cudaMalloc(&d_out_vertices, num_vertices * sizeof(vec3)));
    }

    // Copy vertices to device
    CUDA_CHECK(cudaMemcpy(d_in_vertices, all_vertices.data(), num_vertices * sizeof(vec3), cudaMemcpyHostToDevice));

    // Launch transformation kernel
    int blockSize = 256;
    int gridSize = (num_vertices + blockSize - 1) / blockSize;
    transform_vertices_kernel<<<gridSize, blockSize>>>(
        d_in_vertices, d_out_vertices, num_vertices);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Check for kernel errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
    }

    // Copy transformed vertices back to host
    std::vector<vec3> transformed_vertices(num_vertices);
    CUDA_CHECK(cudaMemcpy(transformed_vertices.data(), d_out_vertices, num_vertices * sizeof(vec3), cudaMemcpyDeviceToHost));

    // Draw triangles
    for (size_t i = 0; i < transformed_vertices.size(); i += 3)
    {
        vec3 clip_pos[3] = {
            transformed_vertices[i],
            transformed_vertices[i + 1],
            transformed_vertices[i + 2]};

        bool visible[3];
        int screen_coords[3][2];

        for (int j = 0; j < 3; j++)
        {
            // Perspective divide
            if (fabsf(clip_pos[j].z) < 0.0001f)
            {
                visible[j] = false;
                continue;
            }

            float inv_w = 1.0f / clip_pos[j].z;
            float screen_x = (clip_pos[j].x * inv_w + 1.0f) * 0.5f * width;
            float screen_y = (clip_pos[j].y * inv_w + 1.0f) * 0.5f * height;

            screen_coords[j][0] = static_cast<int>(screen_x);
            screen_coords[j][1] = static_cast<int>(screen_y);

            visible[j] = (screen_x >= -100 && screen_x < width + 100 &&
                          screen_y >= -100 && screen_y < height + 100);
        }

        // Draw triangle edges
        if (visible[0] && visible[1])
            draw_line(pixels, width, height,
                      screen_coords[0][0], screen_coords[0][1],
                      screen_coords[1][0], screen_coords[1][1], 0xFFFFFFFF);
        if (visible[1] && visible[2])
            draw_line(pixels, width, height,
                      screen_coords[1][0], screen_coords[1][1],
                      screen_coords[2][0], screen_coords[2][1], 0xFFFFFFFF);
        if (visible[2] && visible[0])
            draw_line(pixels, width, height,
                      screen_coords[2][0], screen_coords[2][1],
                      screen_coords[0][0], screen_coords[0][1], 0xFFFFFFFF);
    }
}

int main(int argc, char *argv[])
{
    std::string filename = argc > 1 ? argv[1] : "scene.obj";
    const int image_width = 800;
    const int image_height = 600;

    // Initialize SDL
    if (SDL_Init(SDL_INIT_VIDEO) < 0)
    {
        std::cerr << "SDL init failed: " << SDL_GetError() << "\n";
        return 1;
    }

    SDL_Window *window = SDL_CreateWindow("CUDA Ray Tracer (Fixed)",
                                          SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                                          image_width, image_height, SDL_WINDOW_SHOWN);
    if (!window)
    {
        std::cerr << "Window creation failed: " << SDL_GetError() << "\n";
        return 1;
    }

    SDL_Renderer *renderer = SDL_CreateRenderer(window, -1, SDL_RENDERER_ACCELERATED);
    SDL_Texture *texture = SDL_CreateTexture(renderer,
                                             SDL_PIXELFORMAT_ARGB8888,
                                             SDL_TEXTUREACCESS_STREAMING,
                                             image_width, image_height);

    // Load OBJ file
    try
    {
        load_obj(filename);
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error loading OBJ: " << e.what() << "\n";
        return 1;
    }

    // Initial camera setup
    camera.position = vec3(0, 0, 2);
    camera.target = vec3(0, 0, 0);
    rotation_x = 0.0f;
    rotation_y = 0.0f;

    std::cout << "\nControls:\n";
    std::cout << "Arrow Keys: Rotate model\n";
    std::cout << "W/S: Move camera forward/backward\n";
    std::cout << "A/D: Move camera left/right\n";
    std::cout << "Q/E: Move camera up/down\n";
    std::cout << "R: Toggle between wireframe and ray tracing mode\n";
    std::cout << "ESC: Exit\n\n";

    bool running = true;
    bool need_redraw = true;
    SDL_Event event;

    while (running)
    {
        while (SDL_PollEvent(&event))
        {
            if (event.type == SDL_QUIT)
                running = false;
            else if (event.type == SDL_KEYDOWN)
            {
                switch (event.key.keysym.sym)
                {
                case SDLK_ESCAPE:
                    running = false;
                    break;
                case SDLK_LEFT:
                    rotation_y -= 0.1f;
                    need_redraw = true;
                    break;
                case SDLK_RIGHT:
                    rotation_y += 0.1f;
                    need_redraw = true;
                    break;
                case SDLK_UP:
                    rotation_x -= 0.1f;
                    need_redraw = true;
                    break;
                case SDLK_DOWN:
                    rotation_x += 0.1f;
                    need_redraw = true;
                    break;
                case SDLK_w:
                    camera.position.z -= 0.5f;
                    need_redraw = true;
                    break;
                case SDLK_s:
                    camera.position.z += 0.5f;
                    need_redraw = true;
                    break;
                case SDLK_a:
                    camera.position.x -= 0.5f;
                    need_redraw = true;
                    break;
                case SDLK_d:
                    camera.position.x += 0.5f;
                    need_redraw = true;
                    break;
                case SDLK_q:
                    camera.position.y += 0.5f;
                    need_redraw = true;
                    break;
                case SDLK_e:
                    camera.position.y -= 0.5f;
                    need_redraw = true;
                    break;
                case SDLK_r:
                    ray_tracing_mode = !ray_tracing_mode;
                    std::cout << "Switched to " << (ray_tracing_mode ? "ray tracing" : "wireframe") << " mode\n";
                    need_redraw = true;
                    break;
                }
            }
        }

        if (need_redraw)
        {
            auto start_time = std::chrono::high_resolution_clock::now();
            
            std::vector<uint32_t> pixels(image_width * image_height);
            
            if (ray_tracing_mode)
            {
                render_ray_traced(pixels, image_width, image_height);
            }
            else
            {
                draw_wireframe(pixels, image_width, image_height);
            }

            SDL_UpdateTexture(texture, nullptr, pixels.data(), image_width * sizeof(uint32_t));
            SDL_RenderClear(renderer);
            SDL_RenderCopy(renderer, texture, nullptr, nullptr);
            SDL_RenderPresent(renderer);

            auto end_time = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
            
            static int frame_count = 0;
            if (++frame_count % 10 == 0)  // Print timing every 10 frames
            {
                std::cout << "Frame time: " << duration.count() << "ms ("
                         << (ray_tracing_mode ? "Ray Tracing" : "Wireframe") << ")\n";
            }

            need_redraw = false;
        }

        SDL_Delay(10);
    }

    // Cleanup
    if (d_in_vertices)
        CUDA_CHECK(cudaFree(d_in_vertices));
    if (d_out_vertices)
        CUDA_CHECK(cudaFree(d_out_vertices));
    if (d_triangles)
        CUDA_CHECK(cudaFree(d_triangles));
    if (d_pixels)
        CUDA_CHECK(cudaFree(d_pixels));
    SDL_DestroyTexture(texture);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();

    std::cout << "Done.\n";
    return 0;
}