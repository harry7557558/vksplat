#include "knn.h"

#include <cmath>
#include <stdexcept>

namespace {

inline float radius_sq_bound(float radius) {
    if (!(radius >= 0.0f)) return -1.0f;
    if (radius == 0.0f) return 0.0f;
    const float inf = std::numeric_limits<float>::infinity();
    const float radius_upper = std::nextafter(radius, inf);
    return std::nextafter(radius_upper * radius_upper, inf);
}

} // namespace



// Build flat preorder KD-tree in place over [begin, end)
void NearestNeighbors3D::build_tree(
    std::vector<std::pair<glm::vec3, size_t>>& points,
    size_t begin,
    size_t end,
    int depth
) {
    const size_t count = end - begin;
    const size_t node_idx = nodes.size();
    nodes.push_back({0.0f, -1, begin, count});

    if (count <= kLeafSize) {
        return;
    }

    // Choose the axis with the largest bounding extent
    glm::vec3 bmin = points[begin].first;
    glm::vec3 bmax = bmin;
    for (size_t i = begin + 1; i < end; ++i) {
        const glm::vec3& p = points[i].first;
        if (p.x < bmin.x) bmin.x = p.x;
        if (p.x > bmax.x) bmax.x = p.x;
        if (p.y < bmin.y) bmin.y = p.y;
        if (p.y > bmax.y) bmax.y = p.y;
        if (p.z < bmin.z) bmin.z = p.z;
        if (p.z > bmax.z) bmax.z = p.z;
    }

    // Scaled differences avoid float overflow on extreme coordinates
    const float ex = 0.5f * bmax.x - 0.5f * bmin.x;
    const float ey = 0.5f * bmax.y - 0.5f * bmin.y;
    const float ez = 0.5f * bmax.z - 0.5f * bmin.z;
    int axis = 0;
    if (ey > ex && ey >= ez) {
        axis = 1;
    } else if (ez > ex && ez > ey) {
        axis = 2;
    }

    auto first = points.begin() + static_cast<std::ptrdiff_t>(begin);
    auto last = points.begin() + static_cast<std::ptrdiff_t>(end);

    size_t mid = begin;
    float split_val = 0.5f * bmin[axis] + 0.5f * bmax[axis];
    if (depth < kMaxMidpointDepth && bmax[axis] > bmin[axis]) {
        if (axis == 0) {
            auto it = std::partition(first, last, [split_val](const auto& a) {
                return a.first.x < split_val;
            });
            mid = static_cast<size_t>(it - points.begin());
        } else if (axis == 1) {
            auto it = std::partition(first, last, [split_val](const auto& a) {
                return a.first.y < split_val;
            });
            mid = static_cast<size_t>(it - points.begin());
        } else {
            auto it = std::partition(first, last, [split_val](const auto& a) {
                return a.first.z < split_val;
            });
            mid = static_cast<size_t>(it - points.begin());
        }
    }

    // Fall back to exact median split if midpoint leaves an empty side or depth limit is reached;
    // halving past kMaxMidpointDepth guarantees tree depth < kMaxStackDepth.
    if (mid == begin || mid == end) {
        mid = begin + count / 2;
        auto nth = points.begin() + static_cast<std::ptrdiff_t>(mid);
        if (axis == 0) {
            std::nth_element(first, nth, last, [](const auto& a, const auto& b) {
                return a.first.x < b.first.x;
            });
        } else if (axis == 1) {
            std::nth_element(first, nth, last, [](const auto& a, const auto& b) {
                return a.first.y < b.first.y;
            });
        } else {
            std::nth_element(first, nth, last, [](const auto& a, const auto& b) {
                return a.first.z < b.first.z;
            });
        }
        split_val = points[mid].first[axis];
    }

    nodes[node_idx].axis = axis;
    nodes[node_idx].split_val = split_val;

    // Left subtree immediately follows node_idx in preorder
    build_tree(points, begin, mid, depth + 1);
    const size_t right_idx = nodes.size();
    nodes[node_idx].offset = right_idx;
    build_tree(points, mid, end, depth + 1);
}


// Search KD-tree for k nearest neighbors using squared distances
void NearestNeighbors3D::search_tree(
    const glm::vec3& query_point,
    size_t k,
    std::vector<NeighborResult>& neighbors
) const {
    if (nodes.empty() || k == 0) return;

    const float qx = query_point.x;
    const float qy = query_point.y;
    const float qz = query_point.z;
    const float* px = pts_x.data();
    const float* py = pts_y.data();
    const float* pz = pts_z.data();
    const size_t* pidx = pts_index.data();
    const KDNode* tree = nodes.data();

    auto replace_root = [&neighbors, k](float d2, size_t idx) {
        NeighborResult* h = neighbors.data();
        size_t pos = 0;
        while (true) {
            size_t left = 2 * pos + 1;
            if (left >= k) break;
            size_t largest = left;
            size_t right = left + 1;
            if (right < k && h[right].distance > h[left].distance) {
                largest = right;
            }
            if (!(h[largest].distance > d2)) break;
            h[pos] = h[largest];
            pos = largest;
        }
        h[pos] = {d2, idx};
    };

    struct StackEntry {
        size_t node_idx;
        float bx;
        float by;
        float bz;
        float box_dist2;
    };
    StackEntry stack[kMaxStackDepth];
    size_t sp = 0;

    size_t cur = 0;
    float cur_bx = 0.0f;
    float cur_by = 0.0f;
    float cur_bz = 0.0f;
    float worst_dist2 = std::numeric_limits<float>::infinity();
    bool full = false;

    while (true) {
        const KDNode& node = tree[cur];
        if (node.axis < 0) {
            const size_t begin = node.offset;
            const size_t cnt = node.count;
            const float* lx = px + begin;
            const float* ly = py + begin;
            const float* lz = pz + begin;
            const size_t* lidx = pidx + begin;

            float d2s[kLeafSize];
            if (full) {
                float min_leaf = worst_dist2;
                for (size_t i = 0; i < cnt; ++i) {
                    const float dx = qx - lx[i];
                    const float dy = qy - ly[i];
                    const float dz = qz - lz[i];
                    const float x2 = dx * dx;
                    const float y2 = dy * dy;
                    const float z2 = dz * dz;
                    const float d2 = (x2 + y2) + z2;
                    d2s[i] = d2;
                    if (d2 < min_leaf) min_leaf = d2;
                }
                if (min_leaf < worst_dist2) {
                    for (size_t i = 0; i < cnt; ++i) {
                        if (d2s[i] < worst_dist2) {
                            replace_root(d2s[i], lidx[i]);
                            worst_dist2 = neighbors[0].distance;
                        }
                    }
                }
            } else {
                for (size_t i = 0; i < cnt; ++i) {
                    const float dx = qx - lx[i];
                    const float dy = qy - ly[i];
                    const float dz = qz - lz[i];
                    const float x2 = dx * dx;
                    const float y2 = dy * dy;
                    const float z2 = dz * dz;
                    d2s[i] = (x2 + y2) + z2;
                }
                for (size_t i = 0; i < cnt; ++i) {
                    const float d2 = d2s[i];
                    if (!full) {
                        neighbors.push_back({d2, lidx[i]});
                        if (neighbors.size() == k) {
                            std::make_heap(neighbors.begin(), neighbors.end());
                            worst_dist2 = neighbors[0].distance;
                            full = true;
                        }
                    } else if (d2 < worst_dist2) {
                        replace_root(d2, lidx[i]);
                        worst_dist2 = neighbors[0].distance;
                    }
                }
            }

            // Pop next deferred subtree whose 3D box lower bound can still improve worst_dist2
            bool popped = false;
            while (sp > 0) {
                const StackEntry entry = stack[--sp];
                if (!full || entry.box_dist2 < worst_dist2) {
                    cur = entry.node_idx;
                    cur_bx = entry.bx;
                    cur_by = entry.by;
                    cur_bz = entry.bz;
                    popped = true;
                    break;
                }
            }
            if (!popped) break;
        } else {
            const int axis = node.axis;
            const float diff = query_point[axis] - node.split_val;
            const size_t left_child = cur + 1;
            const size_t right_child = node.offset;
            const size_t near_child = (diff < 0.0f) ? left_child : right_child;
            const size_t far_child = (diff < 0.0f) ? right_child : left_child;
            const float diff2 = diff * diff;

            float fbx = cur_bx;
            float fby = cur_by;
            float fbz = cur_bz;
            if (axis == 0) {
                if (diff2 > fbx) fbx = diff2;
            } else if (axis == 1) {
                if (diff2 > fby) fby = diff2;
            } else {
                if (diff2 > fbz) fbz = diff2;
            }
            const float far_box_d2 = (fbx + fby) + fbz;

            if (!full || far_box_d2 < worst_dist2) {
                stack[sp++] = {far_child, fbx, fby, fbz, far_box_d2};
            }
            cur = near_child;
        }
    }
}


// Search within radius
void NearestNeighbors3D::radius_search_tree(
    const glm::vec3& query_point,
    float radius,
    float radius_sq_upper,
    std::vector<NeighborResult>& neighbors
) const {
    if (nodes.empty() || !(radius >= 0.0f)) return;

    const float qx = query_point.x;
    const float qy = query_point.y;
    const float qz = query_point.z;
    const float* px = pts_x.data();
    const float* py = pts_y.data();
    const float* pz = pts_z.data();
    const size_t* pidx = pts_index.data();
    const KDNode* tree = nodes.data();

    struct StackEntry {
        size_t node_idx;
        float bx;
        float by;
        float bz;
    };
    StackEntry stack[kMaxStackDepth];
    size_t sp = 0;
    stack[sp++] = {0, 0.0f, 0.0f, 0.0f};

    while (sp > 0) {
        const StackEntry entry = stack[--sp];
        const KDNode& node = tree[entry.node_idx];
        if (node.axis < 0) {
            const size_t begin = node.offset;
            const size_t cnt = node.count;
            const float* lx = px + begin;
            const float* ly = py + begin;
            const float* lz = pz + begin;
            const size_t* lidx = pidx + begin;

            float d2s[kLeafSize];
            for (size_t i = 0; i < cnt; ++i) {
                const float dx = qx - lx[i];
                const float dy = qy - ly[i];
                const float dz = qz - lz[i];
                const float x2 = dx * dx;
                const float y2 = dy * dy;
                const float z2 = dz * dz;
                d2s[i] = (x2 + y2) + z2;
            }
            for (size_t i = 0; i < cnt; ++i) {
                if (d2s[i] <= radius_sq_upper) {
                    const float dist = std::sqrt(d2s[i]);
                    if (dist <= radius) {
                        neighbors.push_back({dist, lidx[i]});
                    }
                }
            }
        } else {
            const int axis = node.axis;
            const float diff = query_point[axis] - node.split_val;
            const size_t left_child = entry.node_idx + 1;
            const size_t right_child = node.offset;
            const size_t near_child = (diff < 0.0f) ? left_child : right_child;
            const size_t far_child = (diff < 0.0f) ? right_child : left_child;
            const float diff2 = diff * diff;

            float fbx = entry.bx;
            float fby = entry.by;
            float fbz = entry.bz;
            if (axis == 0) {
                if (diff2 > fbx) fbx = diff2;
            } else if (axis == 1) {
                if (diff2 > fby) fby = diff2;
            } else {
                if (diff2 > fbz) fbz = diff2;
            }
            if ((fbx + fby) + fbz <= radius_sq_upper) {
                stack[sp++] = {far_child, fbx, fby, fbz};
            }
            stack[sp++] = {near_child, entry.bx, entry.by, entry.bz};
        }
    }
}


void NearestNeighbors3D::extract_kneighbors(
    const glm::vec3& query_point,
    size_t k,
    bool return_distance,
    std::vector<NeighborResult>& scratch,
    std::vector<float>& out_distances,
    std::vector<size_t>& out_indices
) const {
    scratch.clear();
    search_tree(query_point, k, scratch);

    if (scratch.size() == k && k > 0) {
        std::sort_heap(scratch.begin(), scratch.end());
    } else {
        std::sort(scratch.begin(), scratch.end());
    }

    const size_t m = scratch.size();
    out_indices.resize(m);
    if (return_distance) {
        out_distances.resize(m);
        for (size_t i = 0; i < m; ++i) {
            out_distances[i] = std::sqrt(scratch[i].distance);
            out_indices[i] = scratch[i].index;
        }
    } else {
        out_distances.clear();
        for (size_t i = 0; i < m; ++i) {
            out_indices[i] = scratch[i].index;
        }
    }
}


void NearestNeighbors3D::extract_radius_neighbors(
    const glm::vec3& query_point,
    float radius,
    float radius_sq_upper,
    bool return_distance,
    std::vector<NeighborResult>& scratch,
    std::vector<float>& out_distances,
    std::vector<size_t>& out_indices
) const {
    scratch.clear();
    radius_search_tree(query_point, radius, radius_sq_upper, scratch);

    std::sort(scratch.begin(), scratch.end());

    const size_t m = scratch.size();
    out_indices.resize(m);
    if (return_distance) {
        out_distances.resize(m);
        for (size_t i = 0; i < m; ++i) {
            out_distances[i] = scratch[i].distance;
            out_indices[i] = scratch[i].index;
        }
    } else {
        out_distances.clear();
        for (size_t i = 0; i < m; ++i) {
            out_indices[i] = scratch[i].index;
        }
    }
}


// Fit the model with training data (similar to sklearn.fit())
void NearestNeighbors3D::fit(const std::vector<glm::vec3>& X) {
    data_points = X;
    nodes.clear();
    pts_x.clear();
    pts_y.clear();
    pts_z.clear();
    pts_index.clear();

    const size_t n = X.size();
    if (n > 0) {
        std::vector<std::pair<glm::vec3, size_t>> indexed_points;
        indexed_points.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            indexed_points.emplace_back(X[i], i);
        }

        nodes.reserve(2 * (n / kLeafSize + 2));
        build_tree(indexed_points, 0, n, 0);

        pts_x.resize(n);
        pts_y.resize(n);
        pts_z.resize(n);
        pts_index.resize(n);
        for (size_t i = 0; i < n; ++i) {
            pts_x[i] = indexed_points[i].first.x;
            pts_y[i] = indexed_points[i].first.y;
            pts_z[i] = indexed_points[i].first.z;
            pts_index[i] = indexed_points[i].second;
        }
    }

    is_fitted = true;
}


// Find k nearest neighbors (similar to sklearn.kneighbors())
std::pair<std::vector<std::vector<float>>, std::vector<std::vector<size_t>>>
NearestNeighbors3D::kneighbors(
    const std::vector<glm::vec3>& X,
    int n_neighbors,
    bool return_distance
) const {
    if (!is_fitted) {
        throw std::runtime_error("Model must be fitted before calling kneighbors()");
    }

    std::vector<std::vector<float>> distances;
    std::vector<std::vector<size_t>> indices;

    if (return_distance) distances.reserve(X.size());
    indices.reserve(X.size());

    const size_t k = (n_neighbors > 0) ? static_cast<size_t>(n_neighbors) : 0;
    std::vector<NeighborResult> scratch;
    scratch.reserve(std::min(k, data_points.size()));

    for (const auto& query_point : X) {
        std::vector<float> query_distances;
        std::vector<size_t> query_indices;
        extract_kneighbors(query_point, k, return_distance, scratch, query_distances, query_indices);
        if (return_distance) distances.push_back(std::move(query_distances));
        indices.push_back(std::move(query_indices));
    }

    return std::make_pair(std::move(distances), std::move(indices));
}


// Find neighbors within a given radius (similar to sklearn.radius_neighbors())
std::pair<std::vector<std::vector<float>>, std::vector<std::vector<size_t>>>
NearestNeighbors3D::radius_neighbors(
    const std::vector<glm::vec3>& X,
    float radius,
    bool return_distance
) const {
    if (!is_fitted) {
        throw std::runtime_error("Model must be fitted before calling radius_neighbors()");
    }

    std::vector<std::vector<float>> distances;
    std::vector<std::vector<size_t>> indices;

    if (return_distance) distances.reserve(X.size());
    indices.reserve(X.size());

    const float radius_sq_upper = radius_sq_bound(radius);

    std::vector<NeighborResult> scratch;
    for (const auto& query_point : X) {
        std::vector<float> query_distances;
        std::vector<size_t> query_indices;
        extract_radius_neighbors(
            query_point, radius, radius_sq_upper, return_distance, scratch, query_distances, query_indices
        );
        if (return_distance) distances.push_back(std::move(query_distances));
        indices.push_back(std::move(query_indices));
    }

    return std::make_pair(std::move(distances), std::move(indices));
}


// Single point k-nearest neighbors query
std::pair<std::vector<float>, std::vector<size_t>>
NearestNeighbors3D::kneighbors_single(const glm::vec3& query_point, int n_neighbors, bool return_distance) const {
    if (!is_fitted) {
        throw std::runtime_error("Model must be fitted before calling kneighbors()");
    }

    const size_t k = (n_neighbors > 0) ? static_cast<size_t>(n_neighbors) : 0;
    std::vector<NeighborResult> scratch;
    scratch.reserve(std::min(k, data_points.size()));

    std::vector<float> query_distances;
    std::vector<size_t> query_indices;
    extract_kneighbors(query_point, k, return_distance, scratch, query_distances, query_indices);
    return std::make_pair(std::move(query_distances), std::move(query_indices));
}


// Single point radius neighbors query
std::pair<std::vector<float>, std::vector<size_t>>
NearestNeighbors3D::radius_neighbors_single(const glm::vec3& query_point, float radius, bool return_distance) const {
    if (!is_fitted) {
        throw std::runtime_error("Model must be fitted before calling radius_neighbors()");
    }

    const float radius_sq_upper = radius_sq_bound(radius);

    std::vector<NeighborResult> scratch;
    std::vector<float> query_distances;
    std::vector<size_t> query_indices;
    extract_radius_neighbors(
        query_point, radius, radius_sq_upper, return_distance, scratch, query_distances, query_indices
    );
    return std::make_pair(std::move(query_distances), std::move(query_indices));
}


// Get the fitted data
const std::vector<glm::vec3>& NearestNeighbors3D::get_data() const {
    if (!is_fitted) {
        throw std::runtime_error("Model must be fitted before accessing data");
    }
    return data_points;
}
