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
__constant__ float c_inv_rotation_matrix[16];
__constant__ float c_view_matrix[16];
__constant__ float c_proj_matrix[16];

// Ray tracing constants
__constant__ float c_camera_pos[3];
__constant__ float c_camera_forward[3];
__constant__ float c_camera_right[3];
__constant__ float c_camera_up[3];
__constant__ float c_camera_fov;
__constant__ float c_camera_aspect;

// Simple BVH node for acceleration
struct BVHNode
{
    float min_x, min_y, min_z;
    float max_x, max_y, max_z;
    int first_triangle;
    int triangle_count;
    int left_child;
    int right_child;
    
    __host__ __device__ BVHNode() : min_x(FLT_MAX), min_y(FLT_MAX), min_z(FLT_MAX),
                                   max_x(-FLT_MAX), max_y(-FLT_MAX), max_z(-FLT_MAX),
                                   first_triangle(-1), triangle_count(0), left_child(-1), right_child(-1) {}
};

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
    vec3 inv_direction;
    
    __host__ __device__ Ray() {}
    __host__ __device__ Ray(const vec3& o, const vec3& d) : origin(o), direction(d) 
    {
        inv_direction = vec3(1.0f / d.x, 1.0f / d.y, 1.0f / d.z);
    }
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
    
    __host__ __device__ vec3 get_centroid() const
    {
        return (v[0] + v[1] + v[2]) * (1.0f / 3.0f);
    }
    
    __host__ __device__ void get_bounds(vec3& min_bound, vec3& max_bound) const
    {
        min_bound = v[0];
        max_bound = v[0];
        
        for (int i = 1; i < 3; i++)
        {
            min_bound.x = fminf(min_bound.x, v[i].x);
            min_bound.y = fminf(min_bound.y, v[i].y);
            min_bound.z = fminf(min_bound.z, v[i].z);
            
            max_bound.x = fmaxf(max_bound.x, v[i].x);
            max_bound.y = fmaxf(max_bound.y, v[i].y);
            max_bound.z = fmaxf(max_bound.z, v[i].z);
        }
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
std::vector<BVHNode> bvh_nodes;
std::vector<int> triangle_indices;
vec3 model_center;
float model_scale = 1.0f;
Camera camera(800, 600);

// Rotation angles
float rotation_x = 0.0f;
float rotation_y = 0.0f;
float last_rotation_x = -999.0f;  // Track if rotation changed
float last_rotation_y = -999.0f;

// Persistent device memory pointers
vec3 *d_in_vertices = nullptr;
vec3 *d_out_vertices = nullptr;
Triangle *d_triangles = nullptr;
Triangle *d_original_triangles = nullptr;
BVHNode *d_bvh_nodes = nullptr;
int *d_triangle_indices = nullptr;
uint32_t *d_pixels = nullptr;
size_t current_allocated = 0;
size_t current_bvh_allocated = 0;

// Rendering mode
bool ray_tracing_mode = false;
bool use_bvh = true;  // BVH acceleration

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

// Fast ray-box intersection
__device__ bool ray_box_intersect(const Ray& ray, const vec3& box_min, const vec3& box_max, float& t_min, float& t_max)
{
    float t1 = (box_min.x - ray.origin.x) * ray.inv_direction.x;
    float t2 = (box_max.x - ray.origin.x) * ray.inv_direction.x;
    
    t_min = fminf(t1, t2);
    t_max = fmaxf(t1, t2);
    
    t1 = (box_min.y - ray.origin.y) * ray.inv_direction.y;
    t2 = (box_max.y - ray.origin.y) * ray.inv_direction.y;
    
    t_min = fmaxf(t_min, fminf(t1, t2));
    t_max = fminf(t_max, fmaxf(t1, t2));
    
    t1 = (box_min.z - ray.origin.z) * ray.inv_direction.z;
    t2 = (box_max.z - ray.origin.z) * ray.inv_direction.z;
    
    t_min = fmaxf(t_min, fminf(t1, t2));
    t_max = fminf(t_max, fmaxf(t1, t2));
    
    return t_max >= t_min && t_max > 0.0f;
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

// Transform triangle by rotation matrix
__device__ Triangle transform_triangle(const Triangle& original_tri)
{
    Triangle transformed_tri;
    
    // Transform vertices
    for (int i = 0; i < 3; i++)
    {
        transformed_tri.v[i] = matrix_multiply(c_rotation_matrix, original_tri.v[i]);
    }
    
    // Transform normal
    transformed_tri.normal = matrix_multiply(c_rotation_matrix, original_tri.normal);
    
    return transformed_tri;
}

// Optimized ray tracing with BVH
__device__ bool trace_ray_bvh(const Ray& ray, const Triangle* triangles, const BVHNode* bvh_nodes, 
                             const int* triangle_indices, HitInfo& hit_info)
{
    int stack[64];  // BVH traversal stack
    int stack_ptr = 0;
    stack[stack_ptr++] = 0;  // Start with root node
    
    bool found_hit = false;
    
    while (stack_ptr > 0)
    {
        int node_idx = stack[--stack_ptr];
        const BVHNode& node = bvh_nodes[node_idx];
        
        // Test ray against bounding box
        float t_min, t_max;
        vec3 box_min(node.min_x, node.min_y, node.min_z);
        vec3 box_max(node.max_x, node.max_y, node.max_z);
        
        if (!ray_box_intersect(ray, box_min, box_max, t_min, t_max) || t_min > hit_info.t)
            continue;
        
        if (node.triangle_count > 0)  // Leaf node
        {
            // Test triangles in this leaf
            for (int i = 0; i < node.triangle_count; i++)
            {
                int tri_idx = triangle_indices[node.first_triangle + i];
                Triangle transformed_tri = transform_triangle(triangles[tri_idx]);
                
                float t;
                vec3 hit_point, normal;
                
                if (ray_triangle_intersect(ray, transformed_tri, t, hit_point, normal))
                {
                    if (t < hit_info.t)
                    {
                        hit_info.hit = true;
                        hit_info.t = t;
                        hit_info.point = hit_point;
                        hit_info.normal = normal;
                        hit_info.triangle_id = tri_idx;
                        found_hit = true;
                    }
                }
            }
        }
        else  // Internal node
        {
            // Add children to stack (closer one first for better early termination)
            if (node.left_child >= 0)
                stack[stack_ptr++] = node.left_child;
            if (node.right_child >= 0)
                stack[stack_ptr++] = node.right_child;
        }
    }
    
    return found_hit;
}

// CUDA kernel for ray generation and tracing
__global__ void ray_trace_kernel(uint32_t* pixels, int width, int height, 
                                const Triangle* triangles, const BVHNode* bvh_nodes,
                                const int* triangle_indices, int num_triangles, bool use_bvh_accel)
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
    
    // Test intersections
    HitInfo closest_hit;
    
    if (use_bvh_accel && bvh_nodes)
    {
        trace_ray_bvh(ray, triangles, bvh_nodes, triangle_indices, closest_hit);
    }
    else
    {
        // Fallback: brute force (but with on-GPU transformation)
        for (int i = 0; i < num_triangles; i++)
        {
            Triangle transformed_tri = transform_triangle(triangles[i]);
            
            float t;
            vec3 hit_point, normal;
            
            if (ray_triangle_intersect(ray, transformed_tri, t, hit_point, normal))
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

// Simple BVH construction
void build_bvh()
{
    if (original_triangles.empty()) return;
    
    std::cout << "Building BVH for " << original_triangles.size() << " triangles...\n";
    
    bvh_nodes.clear();
    triangle_indices.clear();
    
    // Initialize triangle indices
    triangle_indices.resize(original_triangles.size());
    for (size_t i = 0; i < original_triangles.size(); i++)
    {
        triangle_indices[i] = (int)i;
    }
    
    // Simple recursive BVH construction
    std::function<int(int, int)> build_node = [&](int first_tri, int tri_count) -> int
    {
        int node_idx = (int)bvh_nodes.size();
        bvh_nodes.emplace_back();
        BVHNode& node = bvh_nodes[node_idx];
        
        // Calculate bounding box
        vec3 min_bound(FLT_MAX, FLT_MAX, FLT_MAX);
        vec3 max_bound(-FLT_MAX, -FLT_MAX, -FLT_MAX);
        
        for (int i = 0; i < tri_count; i++)
        {
            vec3 tri_min, tri_max;
            original_triangles[triangle_indices[first_tri + i]].get_bounds(tri_min, tri_max);
            
            min_bound.x = fminf(min_bound.x, tri_min.x);
            min_bound.y = fminf(min_bound.y, tri_min.y);
            min_bound.z = fminf(min_bound.z, tri_min.z);
            
            max_bound.x = fmaxf(max_bound.x, tri_max.x);
            max_bound.y = fmaxf(max_bound.y, tri_max.y);
            max_bound.z = fmaxf(max_bound.z, tri_max.z);
        }
        
        node.min_x = min_bound.x; node.min_y = min_bound.y; node.min_z = min_bound.z;
        node.max_x = max_bound.x; node.max_y = max_bound.y; node.max_z = max_bound.z;
        
        // Leaf node if few triangles
        if (tri_count <= 16)
        {
            node.first_triangle = first_tri;
            node.triangle_count = tri_count;
            return node_idx;
        }
        
        // Find best split axis (longest axis)
        vec3 extent = max_bound - min_bound;
        int split_axis = (extent.x > extent.y) ? ((extent.x > extent.z) ? 0 : 2) : ((extent.y > extent.z) ? 1 : 2);
        
        // Sort triangles by centroid along split axis
        std::sort(triangle_indices.begin() + first_tri, triangle_indices.begin() + first_tri + tri_count,
                 [&](int a, int b) {
                     vec3 centroid_a = original_triangles[a].get_centroid();
                     vec3 centroid_b = original_triangles[b].get_centroid();
                     return (split_axis == 0) ? (centroid_a.x < centroid_b.x) :
                            (split_axis == 1) ? (centroid_a.y < centroid_b.y) :
                                               (centroid_a.z < centroid_b.z);
                 });
        
        // Split in half
        int mid = tri_count / 2;
        node.left_child = build_node(first_tri, mid);
        node.right_child = build_node(first_tri + mid, tri_count - mid);
        
        return node_idx;
    };
    
    if (!original_triangles.empty())
    {
        build_node(0, (int)original_triangles.size());
    }
    
    std::cout << "BVH built with " << bvh_nodes.size() << " nodes\n";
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
    
    // Build BVH acceleration structure
    build_bvh();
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

void render_ray_traced(std::vector<uint32_t> &pixels, int width, int height)
{
    // Only update transformation matrices (no triangle copying!)
    update_transformation_matrices();
    
    // Allocate device memory for original triangles if needed (one time only)
    if (!d_original_triangles || current_allocated < original_triangles.size())
    {
        if (d_original_triangles)
            CUDA_CHECK(cudaFree(d_original_triangles));
        
        CUDA_CHECK(cudaMalloc(&d_original_triangles, original_triangles.size() * sizeof(Triangle)));
        CUDA_CHECK(cudaMemcpy(d_original_triangles, original_triangles.data(), 
                   original_triangles.size() * sizeof(Triangle), cudaMemcpyHostToDevice));
        current_allocated = original_triangles.size();
        std::cout << "Copied " << original_triangles.size() << " triangles to GPU (one-time)\n";
    }
    
    // Allocate device memory for BVH if needed (one time only)
    if (use_bvh && !bvh_nodes.empty() && (!d_bvh_nodes || current_bvh_allocated < bvh_nodes.size()))
    {
        if (d_bvh_nodes)
            CUDA_CHECK(cudaFree(d_bvh_nodes));
        if (d_triangle_indices)
            CUDA_CHECK(cudaFree(d_triangle_indices));
        
        CUDA_CHECK(cudaMalloc(&d_bvh_nodes, bvh_nodes.size() * sizeof(BVHNode)));
        CUDA_CHECK(cudaMalloc(&d_triangle_indices, triangle_indices.size() * sizeof(int)));
        
        CUDA_CHECK(cudaMemcpy(d_bvh_nodes, bvh_nodes.data(), 
                   bvh_nodes.size() * sizeof(BVHNode), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_triangle_indices, triangle_indices.data(), 
                   triangle_indices.size() * sizeof(int), cudaMemcpyHostToDevice));
        
        current_bvh_allocated = bvh_nodes.size();
        std::cout << "Copied BVH (" << bvh_nodes.size() << " nodes) to GPU (one-time)\n";
    }
    
    // Allocate device memory for pixels
    if (!d_pixels)
    {
        CUDA_CHECK(cudaMalloc(&d_pixels, width * height * sizeof(uint32_t)));
    }
    
    // Launch ray tracing kernel
    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x, (height + blockSize.y - 1) / blockSize.y);
    
    ray_trace_kernel<<<gridSize, blockSize>>>(d_pixels, width, height, d_original_triangles, 
                                              d_bvh_nodes, d_triangle_indices, 
                                              original_triangles.size(), use_bvh);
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

    SDL_Window *window = SDL_CreateWindow("CUDA Ray Tracer (Optimized)",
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
    std::cout << "B: Toggle BVH acceleration (ray tracing mode only)\n";
    std::cout << "ESC: Exit\n\n";
    
    std::cout << "Performance tips:\n";
    std::cout << "- Ray tracing mode with BVH should be much faster\n";
    std::cout << "- First render may be slower due to GPU memory allocation\n";
    std::cout << "- Large models (800k+ triangles) benefit most from BVH\n\n";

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
                case SDLK_b:
                    if (ray_tracing_mode)
                    {
                        use_bvh = !use_bvh;
                        std::cout << "BVH acceleration " << (use_bvh ? "enabled" : "disabled") << "\n";
                        need_redraw = true;
                    }
                    else
                    {
                        std::cout << "BVH toggle only works in ray tracing mode\n";
                    }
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
                         << (ray_tracing_mode ? (use_bvh ? "RT+BVH" : "RT") : "Wireframe") << ")\n";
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
    if (d_original_triangles)
        CUDA_CHECK(cudaFree(d_original_triangles));
    if (d_bvh_nodes)
        CUDA_CHECK(cudaFree(d_bvh_nodes));
    if (d_triangle_indices)
        CUDA_CHECK(cudaFree(d_triangle_indices));
    if (d_pixels)
        CUDA_CHECK(cudaFree(d_pixels));
    SDL_DestroyTexture(texture);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();

    std::cout << "Done.\n";
    return 0;
}