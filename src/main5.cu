// ENHANCED CUDA RAY TRACER - WITH MATERIALS, REFLECTIONS, AND CAMERA CONTROLS
// Merged with advanced ray tracing features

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

// Ray tracing constants
#define RT_DEPTH 5
#define RT_EPSILON 0.001f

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
    __host__ __device__ vec3 operator*(const vec3 &other) const { return vec3(x * other.x, y * other.y, z * other.z); }
    __host__ __device__ float dot(const vec3 &other) const { return x * other.x + y * other.y + z * other.z; }
    __host__ __device__ vec3 cross(const vec3 &other) const
    {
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
    __host__ __device__ Ray(const vec3 &o, const vec3 &d) : origin(o), direction(d) {}
    __host__ __device__ vec3 at(float t) const { return origin + direction * t; }
};

// Enhanced Material structure
struct Material {
    vec3 color;          // Base color
    float reflectivity;  // 0.0 = no reflection, 1.0 = perfect mirror
    float metallic;      // 0.0 = dielectric, 1.0 = metallic
    float roughness;     // 0.0 = smooth, 1.0 = rough
    vec3 emission;       // Emissive color for light sources

    __host__ __device__ Material() : color(0.8f, 0.8f, 0.8f), reflectivity(0.0f), metallic(0.0f), roughness(0.5f), emission(0, 0, 0) {}
    __host__ __device__ Material(vec3 c, float refl = 0.0f, float metal = 0.0f, float rough = 0.5f, vec3 emit = vec3(0, 0, 0)) 
        : color(c), reflectivity(refl), metallic(metal), roughness(rough), emission(emit) {}
};

struct HitInfo
{
    bool hit;
    float t;
    vec3 point;
    vec3 normal;
    Material material;
    int triangle_id;

    __host__ __device__ HitInfo() : hit(false), t(FLT_MAX), triangle_id(-1) {}
};

struct Triangle
{
    vec3 v[3];
    vec3 normal;
    Material material;

    __host__ __device__ Triangle() {}
    __host__ __device__ Triangle(const vec3 &a, const vec3 &b, const vec3 &c, const Material &mat = Material())
    {
        v[0] = a;
        v[1] = b;
        v[2] = c;
        material = mat;
        // Calculate normal
        vec3 edge1 = b - a;
        vec3 edge2 = c - a;
        normal = edge1.cross(edge2).normalize();
    }
};

// Light structure
struct Light {
    vec3 position;
    vec3 intensity; // RGB intensity
    float radius;   // For soft shadows

    __host__ __device__ Light(vec3 pos, vec3 intens, float r = 0.0f) : position(pos), intensity(intens), radius(r) {}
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
        : position(0, 0, 8), target(0, 0, 0), up(0, 1, 0),
          fov(45.0f), aspect(float(width) / height), near_plane(0.1f), far_plane(100.0f) {}
};

std::vector<Triangle> triangles;
std::vector<Triangle> original_triangles;
vec3 model_center;
float model_scale = 1.0f;
Camera camera(800, 600);

// Rotation angles
float rotation_x = 0.0f;
float rotation_y = 0.0f;

// Zoom
float zoom = 1.0f;

// Persistent device memory pointers
vec3 *d_in_vertices = nullptr;
vec3 *d_out_vertices = nullptr;
Triangle *d_triangles = nullptr;
uint32_t *d_pixels = nullptr;
size_t current_allocated = 0;

// Rendering mode
bool ray_tracing_mode = false;

// Enhanced lighting setup
std::vector<Light> lights;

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
__device__ bool ray_triangle_intersect(const Ray &ray, const Triangle &tri, float &t, vec3 &hit_point, vec3 &normal, Material &material)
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
        material = tri.material;
        return true;
    }

    return false; // Line intersection but not ray intersection
}

// Reflect vector across normal
__device__ vec3 reflect(const vec3 &incident, const vec3 &normal) {
    return incident - normal * 2.0f * incident.dot(normal);
}

// Simple random number generator for CUDA
__device__ float cuda_random(unsigned int &seed) {
    seed = (seed * 1664525U + 1013904223U);
    return float(seed) / 4294967296.0f;
}

// Cosine-weighted hemisphere sampling for diffuse reflections
__device__ vec3 sample_hemisphere(const vec3 &normal, unsigned int &seed) {
    float r1 = cuda_random(seed);
    float r2 = cuda_random(seed);
    
    float cos_theta = sqrtf(r1);
    float sin_theta = sqrtf(1.0f - r1);
    float phi = 2.0f * M_PI * r2;
    
    vec3 w = normal;
    vec3 u = ((fabsf(w.x) > 0.1f) ? vec3(0, 1, 0) : vec3(1, 0, 0)).cross(w).normalize();
    vec3 v = w.cross(u);
    
    return (u * cosf(phi) * sin_theta + v * sinf(phi) * sin_theta + w * cos_theta).normalize();
}

// Enhanced ray tracing with materials and multiple bounces
__device__ vec3 trace_ray(const Ray &ray, const Triangle *triangles, int tri_count, 
                         const Light *lights, int light_count, int depth, unsigned int &seed) {
    if (depth <= 0) return vec3(0, 0, 0);
    
    // Find closest intersection
    HitInfo closest_hit;
    for (int i = 0; i < tri_count; ++i) {
        float t;
        vec3 hit_point, normal;
        Material material;
        
        if (ray_triangle_intersect(ray, triangles[i], t, hit_point, normal, material) && t < closest_hit.t && t > RT_EPSILON) {
            closest_hit.hit = true;
            closest_hit.t = t;
            closest_hit.point = hit_point;
            closest_hit.normal = normal;
            closest_hit.material = material;
            closest_hit.triangle_id = i;
        }
    }
    
    if (!closest_hit.hit) {
        // Sky gradient
        float t = 0.5f * (ray.direction.y + 1.0f);
        return vec3(1.0f, 1.0f, 1.0f) * (1.0f - t) + vec3(0.5f, 0.7f, 1.0f) * t;
    }
    
    // Add emission for light sources
    vec3 color = closest_hit.material.emission;
    
    // Calculate lighting from all light sources
    for (int i = 0; i < light_count; i++) {
        vec3 light_dir = (lights[i].position - closest_hit.point).normalize();
        float light_distance = (lights[i].position - closest_hit.point).length();
        
        // Shadow test
        bool in_shadow = false;
        Ray shadow_ray(closest_hit.point + closest_hit.normal * RT_EPSILON, light_dir);
        
        for (int j = 0; j < tri_count; j++) {
            float shadow_t;
            vec3 shadow_hit, shadow_normal;
            Material shadow_material;
            
            if (ray_triangle_intersect(shadow_ray, triangles[j], shadow_t, shadow_hit, shadow_normal, shadow_material)) {
                if (shadow_t > RT_EPSILON && shadow_t < light_distance - RT_EPSILON) {
                    in_shadow = true;
                    break;
                }
            }
        }
        
        if (!in_shadow) {
            // Lambertian diffuse lighting
            float ndotl = fmaxf(0.0f, closest_hit.normal.dot(light_dir));
            float attenuation = 1.0f / (1.0f + 0.1f * light_distance + 0.01f * light_distance * light_distance);
            
            // Diffuse component
            vec3 diffuse = closest_hit.material.color * lights[i].intensity * ndotl * attenuation * (1.0f - closest_hit.material.metallic);
            
            // Specular component (simplified Blinn-Phong)
            vec3 view_dir = (ray.origin - closest_hit.point).normalize();
            vec3 half_dir = (light_dir + view_dir).normalize();
            float spec_factor = powf(fmaxf(0.0f, closest_hit.normal.dot(half_dir)), 32.0f * (1.0f - closest_hit.material.roughness));
            vec3 specular = lights[i].intensity * spec_factor * attenuation * closest_hit.material.metallic;
            
            color = color + diffuse + specular;
        } else {
            // Ambient lighting in shadow
            color = color + closest_hit.material.color * vec3(0.1f, 0.1f, 0.1f);
        }
    }
    
    // Handle reflections
    if (closest_hit.material.reflectivity > 0.0f && depth > 1) {
        vec3 reflect_dir;
        
        if (closest_hit.material.roughness < 0.1f) {
            // Perfect reflection
            reflect_dir = reflect(ray.direction, closest_hit.normal);
        } else {
            // Rough reflection - sample around the perfect reflection
            vec3 perfect_reflect = reflect(ray.direction, closest_hit.normal);
            reflect_dir = sample_hemisphere(perfect_reflect, seed);
            
            // Blend with perfect reflection based on roughness
            reflect_dir = (perfect_reflect * (1.0f - closest_hit.material.roughness) + 
                          reflect_dir * closest_hit.material.roughness).normalize();
        }
        
        Ray reflect_ray(closest_hit.point + closest_hit.normal * RT_EPSILON, reflect_dir);
        vec3 reflect_color = trace_ray(reflect_ray, triangles, tri_count, lights, light_count, depth - 1, seed);
        
        // Fresnel effect approximation
        float fresnel = powf(1.0f - fmaxf(0.0f, -ray.direction.dot(closest_hit.normal)), 5.0f);
        float final_reflectivity = closest_hit.material.reflectivity * (closest_hit.material.metallic + (1.0f - closest_hit.material.metallic) * fresnel);
        
        color = color * (1.0f - final_reflectivity) + reflect_color * final_reflectivity;
    }
    
    return color;
}

// CUDA kernel for ray generation and tracing
__global__ void ray_trace_kernel(uint32_t *pixels, int width, int height,
                                 const Triangle *triangles, int num_triangles,
                                 const Light *lights, int num_lights)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    // Initialize random seed based on pixel coordinates
    unsigned int seed = (y * width + x) * 1973 + 9277;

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

    // Trace ray with multiple samples for anti-aliasing
    vec3 color = trace_ray(ray, triangles, num_triangles, lights, num_lights, RT_DEPTH, seed);

    // Tone mapping and gamma correction
    // Simple Reinhard tone mapping - component-wise
    color = vec3(color.x / (1.0f + color.x), color.y / (1.0f + color.y), color.z / (1.0f + color.z));
    // Gamma correction
    color = vec3(sqrtf(color.x), sqrtf(color.y), sqrtf(color.z));

    // Convert to pixel format
    uint8_t r = static_cast<uint8_t>(fminf(color.x * 255, 255));
    uint8_t g = static_cast<uint8_t>(fminf(color.y * 255, 255));
    uint8_t b = static_cast<uint8_t>(fminf(color.z * 255, 255));
    pixels[y * width + x] = 0xFF000000 | (r << 16) | (g << 8) | b;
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
    vec3 zoom_position = camera.position * zoom;

    vec3 forward = (camera.target - zoom_position).normalize();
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
        -forward.x, -forward.y, -forward.z, forward.x * camera.position.x + forward.y * camera.position.y + forward.z * camera.position.z,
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
    float cam_pos[3] = {zoom_position.x, zoom_position.y, zoom_position.z};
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

void setup_scene_materials() {
    // Create variety of materials for different parts of the model
    std::vector<Material> material_palette = {
        Material(vec3(0.8f, 0.2f, 0.2f), 0.1f, 0.0f, 0.8f),  // Red plastic
        Material(vec3(0.2f, 0.8f, 0.2f), 0.0f, 0.0f, 0.9f),  // Green matte
        Material(vec3(0.2f, 0.2f, 0.8f), 0.3f, 0.1f, 0.6f),  // Blue slightly metallic
        Material(vec3(0.9f, 0.9f, 0.1f), 0.8f, 0.9f, 0.1f),  // Gold metal
        Material(vec3(0.8f, 0.8f, 0.8f), 0.9f, 1.0f, 0.05f), // Chrome mirror
        Material(vec3(0.7f, 0.3f, 0.1f), 0.0f, 0.0f, 0.7f),  // Brown leather
        Material(vec3(0.9f, 0.9f, 0.9f), 0.1f, 0.0f, 0.1f),  // White ceramic
        Material(vec3(0.1f, 0.1f, 0.1f), 0.2f, 0.8f, 0.3f)   // Dark metal
    };
    
    // Assign materials to triangles based on position or index
    for (size_t i = 0; i < triangles.size(); i++) {
        triangles[i].material = material_palette[i % material_palette.size()];
        original_triangles[i].material = triangles[i].material;
    }
    
    // Setup lights
    lights.clear();
    lights.push_back(Light(vec3(3.0f, 4.0f, 2.0f), vec3(0.8f, 0.8f, 0.7f))); // Main light
    lights.push_back(Light(vec3(-2.0f, 3.0f, -1.0f), vec3(0.3f, 0.4f, 0.6f))); // Fill light
    lights.push_back(Light(vec3(0.0f, -2.0f, 3.0f), vec3(0.2f, 0.2f, 0.3f))); // Back light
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

        min_bounds.x = std::min(min_bounds.x, v.x);
        min_bounds.y = std::min(min_bounds.y, v.y);
        min_bounds.z = std::min(min_bounds.z, v.z);

        max_bounds.x = std::max(max_bounds.x, v.x);
        max_bounds.y = std::max(max_bounds.y, v.y);
        max_bounds.z = std::max(max_bounds.z, v.z);
    }

    model_center = (min_bounds + max_bounds) * 0.5f;
    vec3 size = max_bounds - min_bounds;
    model_scale = 3.0f / std::max({size.x, size.y, size.z});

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

                vertices[i] = all_vertices[vi];
                // Normalize vertex
                vertices[i] = (vertices[i] - model_center) * model_scale;
            }

            if (valid_triangle)
            {
                Triangle tri(vertices[0], vertices[1], vertices[2]);
                triangles.push_back(tri);
                original_triangles.push_back(tri);
            }
        }
    }

    std::cout << "Extracted " << triangles.size() << " triangles.\n";
    
    // Setup materials after loading
    setup_scene_materials();
}

void draw_line(std::vector<uint32_t> &pixels, int width, int height,
               int x0, int y0, int x1, int y1, uint32_t color)
{
    int dx = abs(x1 - x0);
    int dy = abs(y1 - y0);
    int sx = x0 < x1 ? 1 : -1;
    int sy = y0 < y1 ? 1 : -1;
    int err = dx - dy;

    while (true)
    {
        if (x0 >= 0 && x0 < width && y0 >= 0 && y0 < height)
        {
            pixels[y0 * width + x0] = color;
        }

        if (x0 == x1 && y0 == y1)
            break;

        int e2 = 2 * err;
        if (e2 > -dy)
        {
            err -= dy;
            x0 += sx;
        }
        if (e2 < dx)
        {
            err += dx;
            y0 += sy;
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
    triangles = original_triangles;

    for (auto &tri : triangles)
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
    if (triangles.empty())
    {
        std::fill(pixels.begin(), pixels.end(), 0xFFFFFFFF); // White background
        return;
    }

    // Apply current rotation to triangles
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

    // Allocate device memory for lights
    Light *d_lights = nullptr;
    if (!lights.empty()) {
        CUDA_CHECK(cudaMalloc(&d_lights, lights.size() * sizeof(Light)));
        CUDA_CHECK(cudaMemcpy(d_lights, lights.data(), lights.size() * sizeof(Light), cudaMemcpyHostToDevice));
    }

    // Copy transformed triangles to device
    CUDA_CHECK(cudaMemcpy(d_triangles, triangles.data(), triangles.size() * sizeof(Triangle), cudaMemcpyHostToDevice));

    // Launch ray tracing kernel with optimal block size
    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x, (height + blockSize.y - 1) / blockSize.y);

    ray_trace_kernel<<<gridSize, blockSize>>>(d_pixels, width, height, d_triangles, triangles.size(), 
                                             d_lights, lights.size());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Check for kernel errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        printf("CUDA ray tracing error: %s\n", cudaGetErrorString(err));
    }

    // Copy result back to host
    CUDA_CHECK(cudaMemcpy(pixels.data(), d_pixels, width * height * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    // Cleanup device lights memory
    if (d_lights) {
        CUDA_CHECK(cudaFree(d_lights));
    }
}

// Project 3D point to 2D screen coordinates with proper 3D pipeline
bool project_point(const vec3 &world_pos, int width, int height, int &x, int &y)
{
    // Apply rotation
    float rotation_matrix[16];
    float cx = cosf(rotation_x), sx = sinf(rotation_x);
    float cy = cosf(rotation_y), sy = sinf(rotation_y);

    rotation_matrix[0] = cy;
    rotation_matrix[4] = 0;
    rotation_matrix[8] = sy;
    rotation_matrix[12] = 0;
    rotation_matrix[1] = sx * sy;
    rotation_matrix[5] = cx;
    rotation_matrix[9] = -sx * cy;
    rotation_matrix[13] = 0;
    rotation_matrix[2] = -cx * sy;
    rotation_matrix[6] = sx;
    rotation_matrix[10] = cx * cy;
    rotation_matrix[14] = 0;
    rotation_matrix[3] = 0;
    rotation_matrix[7] = 0;
    rotation_matrix[11] = 0;
    rotation_matrix[15] = 1;

    vec3 rotated = matrix_multiply(rotation_matrix, world_pos);

    vec3 zoom_position = camera.position * zoom;

    // Apply view transformation
    vec3 forward = (camera.target - zoom_position).normalize();
    vec3 right = vec3(forward.y * camera.up.z - forward.z * camera.up.y,
                      forward.z * camera.up.x - forward.x * camera.up.z,
                      forward.x * camera.up.y - forward.y * camera.up.x)
                     .normalize();
    vec3 up = vec3(right.y * forward.z - right.z * forward.y,
                   right.z * forward.x - right.x * forward.z,
                   right.x * forward.y - right.y * forward.x);

    float view_matrix[16];
    view_matrix[0] = right.x;
    view_matrix[4] = right.y;
    view_matrix[8] = right.z;
    view_matrix[12] = -(right.x * zoom_position.x + right.y * zoom_position.y + right.z * zoom_position.z);
    view_matrix[13] = -(up.x * zoom_position.x + up.y * zoom_position.y + up.z * zoom_position.z);
    view_matrix[14] = forward.x * zoom_position.x + forward.y * zoom_position.y + forward.z * zoom_position.z;
    view_matrix[1] = up.x;
    view_matrix[5] = up.y;
    view_matrix[9] = up.z;
    view_matrix[2] = -forward.x;
    view_matrix[6] = -forward.y;
    view_matrix[10] = -forward.z;
    view_matrix[3] = 0;
    view_matrix[7] = 0;
    view_matrix[11] = 0;
    view_matrix[15] = 1;

    vec3 view_pos = matrix_multiply(view_matrix, rotated);

    // Apply projection
    float f = 1.0f / tanf(camera.fov * 0.5f * (float)M_PI / 180.0f);
    float range = camera.far_plane - camera.near_plane;

    float proj_matrix[16];
    proj_matrix[0] = f / camera.aspect;
    proj_matrix[4] = 0;
    proj_matrix[8] = 0;
    proj_matrix[12] = 0;
    proj_matrix[1] = 0;
    proj_matrix[5] = f;
    proj_matrix[9] = 0;
    proj_matrix[13] = 0;
    proj_matrix[2] = 0;
    proj_matrix[6] = 0;
    proj_matrix[10] = -(camera.far_plane + camera.near_plane) / range;
    proj_matrix[14] = -2 * camera.far_plane * camera.near_plane / range;
    proj_matrix[3] = 0;
    proj_matrix[7] = 0;
    proj_matrix[11] = -1;
    proj_matrix[15] = 0;

    vec3 clip_pos = matrix_multiply(proj_matrix, view_pos);

    // Check if behind camera
    if (clip_pos.z < -1.0f || clip_pos.z > 1.0f)
        return false;

    // Convert to screen coordinates
    x = static_cast<int>((clip_pos.x + 1.0f) * 0.5f * width);
    y = static_cast<int>((1.0f - clip_pos.y) * 0.5f * height);

    return (x >= -100 && x < width + 100 && y >= -100 && y < height + 100);
}

void draw_wireframe(std::vector<uint32_t> &pixels, int width, int height)
{
    // Black background
    std::fill(pixels.begin(), pixels.end(), 0xFF000000);

    if (triangles.empty())
        return;

    uint32_t line_color = 0xFFFFFFFF; // White lines

    for (const auto &tri : triangles)
    {
        // Project each vertex to screen space
        int x[3], y[3];
        bool visible[3];

        for (int i = 0; i < 3; i++)
        {
            visible[i] = project_point(tri.v[i], width, height, x[i], y[i]);
        }

        // Draw triangle edges if vertices are visible
        for (int i = 0; i < 3; i++)
        {
            int next = (i + 1) % 3;
            if (visible[i] && visible[next])
            {
                draw_line(pixels, width, height, x[i], y[i], x[next], y[next], line_color);
            }
        }
    }
}

// Cleanup function
void cleanup_gpu_memory()
{
    if (d_triangles)
    {
        CUDA_CHECK(cudaFree(d_triangles));
        d_triangles = nullptr;
    }
    if (d_pixels)
    {
        CUDA_CHECK(cudaFree(d_pixels));
        d_pixels = nullptr;
    }
    if (d_in_vertices)
    {
        CUDA_CHECK(cudaFree(d_in_vertices));
        d_in_vertices = nullptr;
    }
    if (d_out_vertices)
    {
        CUDA_CHECK(cudaFree(d_out_vertices));
        d_out_vertices = nullptr;
    }
}

// Main function
int main(int argc, char *argv[])
{
    // Parse command line arguments
    std::string filename = "scene.obj"; // Default filename
    if (argc > 1)
    {
        filename = argv[1];
    }

    // Initialize SDL
    if (SDL_Init(SDL_INIT_VIDEO) < 0)
    {
        std::cerr << "SDL could not initialize! SDL_Error: " << SDL_GetError() << std::endl;
        return -1;
    }

    const int SCREEN_WIDTH = 800;
    const int SCREEN_HEIGHT = 600;
    const float ROTATE_STEP = 0.05f;

    // Create window
    SDL_Window *window = SDL_CreateWindow("Enhanced CUDA Ray Tracer - Press R to toggle Ray Tracing",
                                          SDL_WINDOWPOS_UNDEFINED, SDL_WINDOWPOS_UNDEFINED,
                                          SCREEN_WIDTH, SCREEN_HEIGHT, SDL_WINDOW_SHOWN);
    if (window == nullptr)
    {
        std::cerr << "Window could not be created! SDL_Error: " << SDL_GetError() << std::endl;
        SDL_Quit();
        return -1;
    }

    // Create renderer
    SDL_Renderer *renderer = SDL_CreateRenderer(window, -1, SDL_RENDERER_ACCELERATED);
    if (renderer == nullptr)
    {
        std::cerr << "Renderer could not be created! SDL_Error: " << SDL_GetError() << std::endl;
        SDL_DestroyWindow(window);
        SDL_Quit();
        return -1;
    }

    // Create texture for pixel buffer
    SDL_Texture *texture = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGBA8888,
                                             SDL_TEXTUREACCESS_STREAMING, SCREEN_WIDTH, SCREEN_HEIGHT);
    if (texture == nullptr)
    {
        std::cerr << "Texture could not be created! SDL_Error: " << SDL_GetError() << std::endl;
        SDL_DestroyRenderer(renderer);
        SDL_DestroyWindow(window);
        SDL_Quit();
        return -1;
    }

    // Initialize CUDA
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "Using GPU: " << prop.name << std::endl;

    // Load OBJ file
    try
    {
        load_obj(filename);
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error loading OBJ file: " << e.what() << std::endl;
        cleanup_gpu_memory();
        SDL_DestroyTexture(texture);
        SDL_DestroyRenderer(renderer);
        SDL_DestroyWindow(window);
        SDL_Quit();
        return -1;
    }

    // Pixel buffer
    std::vector<uint32_t> pixels(SCREEN_WIDTH * SCREEN_HEIGHT);

    // Main loop
    bool quit = false;
    SDL_Event e;

    std::cout << "Controls:\n";
    std::cout << "  Arrow keys: Rotate model\n";
    std::cout << "  W/S: Zoom in/out\n";
    std::cout << "  R: Toggle ray tracing mode\n";
    std::cout << "  1-8: Change material presets\n";
    std::cout << "  ESC: Exit\n";
    std::cout << "Current mode: " << (ray_tracing_mode ? "Ray Tracing (Enhanced)" : "Wireframe") << std::endl;

    auto last_time = std::chrono::high_resolution_clock::now();
    int frame_count = 0;

    while (!quit)
    {
        // Handle events
        while (SDL_PollEvent(&e) != 0)
        {
            if (e.type == SDL_QUIT)
            {
                quit = true;
            }
            else if (e.type == SDL_KEYDOWN)
            {
                switch (e.key.keysym.sym)
                {
                case SDLK_ESCAPE:
                    quit = true;
                    break;
                case SDLK_r:
                    ray_tracing_mode = !ray_tracing_mode;
                    std::cout << "Switched to " << (ray_tracing_mode ? "Ray Tracing (Enhanced)" : "Wireframe") << " mode" << std::endl;
                    break;
                case SDLK_LEFT:
                    rotation_y -= ROTATE_STEP;
                    break;
                case SDLK_RIGHT:
                    rotation_y += ROTATE_STEP;
                    break;
                case SDLK_UP:
                    rotation_x -= ROTATE_STEP;
                    break;
                case SDLK_DOWN:
                    rotation_x += ROTATE_STEP;
                    break;
                case SDLK_w:
                    zoom = std::min(3.0f, zoom + 0.1f);
                    break;
                case SDLK_s:
                    zoom = std::max(0.1f, zoom - 0.1f);
                    break;
                case SDLK_1:
                case SDLK_2:
                case SDLK_3:
                case SDLK_4:
                case SDLK_5:
                case SDLK_6:
                case SDLK_7:
                case SDLK_8:
                    {
                        int preset = e.key.keysym.sym - SDLK_1;
                        setup_scene_materials();
                        std::cout << "Applied material preset " << (preset + 1) << std::endl;
                    }
                    break;
                }

                // Clamp rotation_x to prevent flipping
                rotation_x = std::max(-1.5f, std::min(1.5f, rotation_x));
            }
        }

        // Render
        auto render_start = std::chrono::high_resolution_clock::now();

        if (ray_tracing_mode)
        {
            render_ray_traced(pixels, SCREEN_WIDTH, SCREEN_HEIGHT);
        }
        else
        {
            draw_wireframe(pixels, SCREEN_WIDTH, SCREEN_HEIGHT);
        }

        auto render_end = std::chrono::high_resolution_clock::now();

        // Update texture
        void *texture_pixels;
        int pitch;
        if (SDL_LockTexture(texture, nullptr, &texture_pixels, &pitch) == 0)
        {
            std::memcpy(texture_pixels, pixels.data(), pixels.size() * sizeof(uint32_t));
            SDL_UnlockTexture(texture);
        }

        // Clear and render
        SDL_SetRenderDrawColor(renderer, 0, 0, 0, 255);
        SDL_RenderClear(renderer);
        SDL_RenderCopy(renderer, texture, nullptr, nullptr);
        SDL_RenderPresent(renderer);

        // Calculate and display FPS
        frame_count++;
        auto current_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(current_time - last_time);

        if (duration.count() >= 5000) // Every 5 seconds
        {
            auto render_time = std::chrono::duration_cast<std::chrono::microseconds>(render_end - render_start);
            double fps = frame_count * 1000.0 / duration.count();
            std::cout << "FPS: " << fps << " | Render time: " << render_time.count() / 1000.0 << "ms | Mode: "
                      << (ray_tracing_mode ? "Ray Tracing (Enhanced)" : "Wireframe") 
                      << " | Triangles: " << triangles.size() << std::endl;

            frame_count = 0;
            last_time = current_time;
        }
    }

    // Cleanup
    cleanup_gpu_memory();
    SDL_DestroyTexture(texture);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();

    return 0;
}