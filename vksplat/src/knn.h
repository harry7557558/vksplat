#pragma once

#include <vector>
#include <algorithm>
#include <limits>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>


class NearestNeighbors3D {
private:
    static constexpr size_t kLeafSize = 32;
    static constexpr int kMaxMidpointDepth = 32;
    static constexpr size_t kMaxStackDepth = 96;

    struct KDNode {
        float split_val;
        int axis;       // Split axis (0=x, 1=y, 2=z), or -1 for leaf
        size_t offset;  // Internal: right child index (left is idx + 1); Leaf: start in pts_*
        size_t count;   // Leaf: number of points
    };

    struct NeighborResult {
        float distance; // Squared distance during kNN search; Euclidean distance when extracted
        size_t index;

        bool operator>(const NeighborResult& other) const {
            return distance > other.distance;
        }
        bool operator<(const NeighborResult& other) const {
            return distance < other.distance;
        }
    };

    std::vector<KDNode> nodes;
    std::vector<float> pts_x;
    std::vector<float> pts_y;
    std::vector<float> pts_z;
    std::vector<size_t> pts_index;
    std::vector<glm::vec3> data_points;
    bool is_fitted;

    // Build flat preorder KD-tree in place over [begin, end)
    void build_tree(
        std::vector<std::pair<glm::vec3, size_t>>& points,
        size_t begin,
        size_t end,
        int depth = 0
    );

    // Search KD-tree for k nearest neighbors using squared distances
    void search_tree(
        const glm::vec3& query_point,
        size_t k,
        std::vector<NeighborResult>& neighbors
    ) const;

    // Search within radius
    void radius_search_tree(
        const glm::vec3& query_point,
        float radius,
        float radius_sq_upper,
        std::vector<NeighborResult>& neighbors
    ) const;

    void extract_kneighbors(
        const glm::vec3& query_point,
        size_t k,
        bool return_distance,
        std::vector<NeighborResult>& scratch,
        std::vector<float>& out_distances,
        std::vector<size_t>& out_indices
    ) const;

    void extract_radius_neighbors(
        const glm::vec3& query_point,
        float radius,
        float radius_sq_upper,
        bool return_distance,
        std::vector<NeighborResult>& scratch,
        std::vector<float>& out_distances,
        std::vector<size_t>& out_indices
    ) const;

public:
    NearestNeighbors3D() : is_fitted(false) {}

    // Fit the model with training data (similar to sklearn.fit())
    void fit(const std::vector<glm::vec3>& X);

    // Find k nearest neighbors (similar to sklearn.kneighbors())
    std::pair<std::vector<std::vector<float>>, std::vector<std::vector<size_t>>>
    kneighbors(
        const std::vector<glm::vec3>& X,
        int n_neighbors = 5,
        bool return_distance = true
    ) const;

    // Find neighbors within a given radius (similar to sklearn.radius_neighbors())
    std::pair<std::vector<std::vector<float>>, std::vector<std::vector<size_t>>>
    radius_neighbors(
        const std::vector<glm::vec3>& X,
        float radius,
        bool return_distance = true
    ) const;

    // Single point k-nearest neighbors query
    std::pair<std::vector<float>, std::vector<size_t>>
    kneighbors_single(const glm::vec3& query_point, int n_neighbors = 5, bool return_distance = true) const;

    // Single point radius neighbors query
    std::pair<std::vector<float>, std::vector<size_t>>
    radius_neighbors_single(const glm::vec3& query_point, float radius, bool return_distance = true) const;

    // Get the fitted data
    const std::vector<glm::vec3>& get_data() const;

    // Check if model is fitted
    bool is_fitted_model() const {
        return is_fitted;
    }

    // Get number of samples in fitted data
    size_t n_samples() const {
        return is_fitted ? data_points.size() : 0;
    }
};
