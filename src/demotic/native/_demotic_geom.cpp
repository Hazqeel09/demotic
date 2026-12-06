// Demotic Native C++17 + OpenMP Structural Geometry Engine
//
// Implements three exact, publication-grade algorithms accelerated with 3D
// spatial hash grids and OpenMP multi-threading:
//
// 1. Exact Connolly (1983) / Lawrence & Colman (1993) Molecular Surface
//    Shape Complementarity (Sc): convex spherical caps, toroidal saddle
//    patches (with exact self-intersecting cusp handling for both atoms),
//    concave re-entrant spherical triangles, peripheral band trimming (1.5 A),
//    and Gaussian-weighted normal dot-product median Sc.
//
// 2. Multi-Probe SASA & Local Packing Density (inspired by Sheffler & Baker 2009
//    RosettaHoles): golden-spiral spherical quadrature across multiple probe radii
//    measuring interstitial voids among buried atoms.
//
// 3. All-Atom MolProbity-Style Clashscore (Word et al. 1999; Williams et al.
//    2018): non-bonded steric overlaps >= 0.40 A per 1,000 atoms, with exact
//    1-2/1-3/1-4 exclusion CSR graph and H-bond overlap allowance (0.60 A).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    Vec3() = default;
    Vec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}

    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    Vec3 operator/(double s) const { return {x / s, y / s, z / s}; }

    double dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
    Vec3 cross(const Vec3& o) const {
        return {
            y * o.z - z * o.y,
            z * o.x - x * o.z,
            x * o.y - y * o.x
        };
    }
    double norm2() const { return x * x + y * y + z * z; }
    double norm() const { return std::sqrt(norm2()); }
    double dist2(const Vec3& o) const {
        double dx = x - o.x, dy = y - o.y, dz = z - o.z;
        return dx * dx + dy * dy + dz * dz;
    }
    double dist(const Vec3& o) const { return std::sqrt(dist2(o)); }

    bool normalize() {
        double n = norm();
        if (n <= 1e-15) return false;
        x /= n;
        y /= n;
        z /= n;
        return true;
    }
};

inline bool is_finite_vec3(const Vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

constexpr double kMaxAtomRadius = 100.0;
constexpr double kMaxProbeRadius = 50.0;
constexpr double kMaxDotDensity = 500.0;
constexpr double kMaxSeparationCutoff = 25.0;
constexpr int kMaxNProbes = 1024;
constexpr int kMaxSpherePts = 100000;
constexpr int kMaxGridSpan = 32;

// Fast 3D spatial hash grid for O(1) expected radius queries.
struct CellKey {
    int64_t x, y, z;
    bool operator==(const CellKey& o) const {
        return x == o.x && y == o.y && z == o.z;
    }
};

struct CellKeyHash {
    std::size_t operator()(const CellKey& k) const noexcept {
        uint64_t h1 = static_cast<uint64_t>(k.x) * 73856093ULL;
        uint64_t h2 = static_cast<uint64_t>(k.y) * 19349663ULL;
        uint64_t h3 = static_cast<uint64_t>(k.z) * 83492791ULL;
        return static_cast<std::size_t>(h1 ^ h2 ^ h3);
    }
};

class SpatialGrid {
public:
    explicit SpatialGrid(double cell_size) : cell_size_(cell_size > 1e-6 ? cell_size : 1.0) {}

    void build(const std::vector<Vec3>& pts) {
        cells_.clear();
        cells_.reserve(pts.size() * 2 + 16);
        for (int i = 0; i < static_cast<int>(pts.size()); ++i) {
            cells_[key_of(pts[i])].push_back(i);
        }
    }

    CellKey key_of(const Vec3& p) const {
        if (!is_finite_vec3(p)) {
            return {0, 0, 0};
        }
        double fx = std::floor(p.x / cell_size_);
        double fy = std::floor(p.y / cell_size_);
        double fz = std::floor(p.z / cell_size_);
        constexpr double kLim = 1.0e15;
        fx = std::clamp(fx, -kLim, kLim);
        fy = std::clamp(fy, -kLim, kLim);
        fz = std::clamp(fz, -kLim, kLim);
        return {
            static_cast<int64_t>(fx),
            static_cast<int64_t>(fy),
            static_cast<int64_t>(fz)
        };
    }

    template <typename Fn>
    void query_radius(const Vec3& p, double radius, Fn&& callback) const {
        if (!is_finite_vec3(p) || !std::isfinite(radius) || radius < 0.0) {
            return;
        }
        double raw_span = std::ceil(radius / cell_size_);
        if (!std::isfinite(raw_span) || raw_span > static_cast<double>(kMaxGridSpan)) {
            // Exact linear cell fallback prevents O(span^3) hangs on huge query radii
            for (const auto& kv : cells_) {
                for (int idx : kv.second) {
                    if (!callback(idx)) return;
                }
            }
            return;
        }
        int span = static_cast<int>(raw_span);
        CellKey c = key_of(p);
        for (int dx = -span; dx <= span; ++dx) {
            for (int dy = -span; dy <= span; ++dy) {
                for (int dz = -span; dz <= span; ++dz) {
                    auto it = cells_.find({c.x + dx, c.y + dy, c.z + dz});
                    if (it == cells_.end()) continue;
                    for (int idx : it->second) {
                        if (!callback(idx)) return;
                    }
                }
            }
        }
    }

    // Exact nearest neighbor via expanding shell search in the spatial grid.
    int nearest(const Vec3& p, const std::vector<Vec3>& pts, double& out_d2) const {
        if (pts.empty()) {
            out_d2 = std::numeric_limits<double>::infinity();
            return -1;
        }
        CellKey c = key_of(p);
        double best_d2 = std::numeric_limits<double>::infinity();
        int best_idx = -1;

        // First search shells 0..max_shell until best_d2 is guaranteed <= shell lower bound
        for (int r = 0; r <= 64; ++r) {
            double shell_min_dist = (r <= 1) ? 0.0 : (static_cast<double>(r - 1) * cell_size_);
            if (best_idx >= 0 && best_d2 <= shell_min_dist * shell_min_dist) {
                break;
            }
            for (int dx = -r; dx <= r; ++dx) {
                for (int dy = -r; dy <= r; ++dy) {
                    for (int dz = -r; dz <= r; ++dz) {
                        if (r > 0 && std::abs(dx) < r && std::abs(dy) < r && std::abs(dz) < r) {
                            continue;
                        }
                        auto it = cells_.find({c.x + dx, c.y + dy, c.z + dz});
                        if (it == cells_.end()) continue;
                        for (int idx : it->second) {
                            double d2 = p.dist2(pts[idx]);
                            if (d2 < best_d2) {
                                best_d2 = d2;
                                best_idx = idx;
                            }
                        }
                    }
                }
            }
        }
        // Fallback linear scan if dots are extraordinarily far apart (> 64 cells)
        if (best_idx < 0) {
            for (int i = 0; i < static_cast<int>(pts.size()); ++i) {
                double d2 = p.dist2(pts[i]);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_idx = i;
                }
            }
        }
        out_d2 = best_d2;
        return best_idx;
    }

private:
    double cell_size_;
    std::unordered_map<CellKey, std::vector<int>, CellKeyHash> cells_;
};

// ---------------------------------------------------------------------------
// Connolly (1983) / Lawrence & Colman (1993) Shape Complementarity Helpers
// ---------------------------------------------------------------------------

struct ScAtom {
    Vec3 coor;
    double radius = 1.8;
    double density = 15.0;
    int mol = 0;
    int natom = 0;
    bool far = false;
    bool accessible = false;
    std::vector<int> neighbors;  // same-molecule neighbors sorted by distance
};

struct ScProbe {
    int a[3];
    double height = 0.0;
    Vec3 point;
    Vec3 alt;
};

struct ScDot {
    Vec3 coor;
    Vec3 outnml;
    double area = 0.0;
    bool buried = false;
    int mol = 0;
};

double sample_arc_segment(
    const Vec3& cen, double rad, const Vec3& x, const Vec3& y,
    double angle, double density, std::vector<Vec3>& points
) {
    points.clear();
    if (rad <= 1e-12 || angle <= 1e-12 || density <= 0.0) return 0.0;
    double delta = 1.0 / (std::sqrt(density) * rad);
    double a = -0.5 * delta;
    const int max_sub = 100000;
    for (int step = 0; step < max_sub; ++step) {
        a += delta;
        if (a > angle) break;
        double c = rad * std::cos(a);
        double s = rad * std::sin(a);
        points.push_back(cen + x * c + y * s);
    }
    if (points.empty()) return 0.0;
    return rad * angle / static_cast<double>(points.size());
}

double sample_arc(
    const Vec3& cen, double rad, const Vec3& axis, double density,
    const Vec3& x, const Vec3& v, std::vector<Vec3>& points
) {
    Vec3 y = axis.cross(x);
    double dt1 = v.dot(x);
    double dt2 = v.dot(y);
    double angle = std::atan2(dt2, dt1);
    if (angle < 0.0) angle += 2.0 * kPi;
    return sample_arc_segment(cen, rad, x, y, angle, density, points);
}

double sample_circle(
    const Vec3& cen, double rad, const Vec3& axis, double density,
    std::vector<Vec3>& points
) {
    Vec3 v1(
        axis.y * axis.y + axis.z * axis.z,
        axis.x * axis.x + axis.z * axis.z,
        axis.x * axis.x + axis.y * axis.y
    );
    if (!v1.normalize() || std::abs(v1.dot(axis)) > 0.99) {
        v1 = Vec3(1.0, 0.0, 0.0);
        if (std::abs(v1.dot(axis)) > 0.99) {
            v1 = Vec3(0.0, 1.0, 0.0);
        }
    }
    Vec3 v2 = axis.cross(v1);
    v2.normalize();
    Vec3 x = axis.cross(v2);
    x.normalize();
    Vec3 y = axis.cross(x);
    return sample_arc_segment(cen, rad, x, y, 2.0 * kPi, density, points);
}

double dist_point_to_line(const Vec3& cen, const Vec3& axis, const Vec3& pnt) {
    Vec3 v = pnt - cen;
    double dt = v.dot(axis);
    double d2 = v.norm2() - dt * dt;
    return d2 > 0.0 ? std::sqrt(d2) : 0.0;
}

bool is_dot_buried(
    const Vec3& pcen, int other_mol, double rp, double max_other_rad,
    const std::vector<ScAtom>& atoms, const SpatialGrid& other_grid
) {
    bool buried = false;
    double search_r = max_other_rad + rp + 1e-6;
    other_grid.query_radius(pcen, search_r, [&](int idx) {
        const ScAtom& b = atoms[idx];
        if (b.mol != other_mol) return true;
        double erl = b.radius + rp;
        if (pcen.dist2(b.coor) <= erl * erl) {
            buried = true;
            return false;
        }
        return true;
    });
    return buried;
}

double compute_median(std::vector<double>& vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    size_t n = vals.size();
    if (n % 2 == 1) {
        return vals[n / 2];
    }
    return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

// Golden-spiral Fibonacci points on unit sphere (rotationally uniform quadrature)
std::vector<Vec3> fibonacci_sphere(int n_pts) {
    std::vector<Vec3> pts;
    pts.reserve(n_pts);
    const double golden_angle = kPi * (3.0 - std::sqrt(5.0));
    for (int i = 0; i < n_pts; ++i) {
        double y = 1.0 - (2.0 * (i + 0.5)) / static_cast<double>(n_pts);
        double r = std::sqrt(std::max(0.0, 1.0 - y * y));
        double theta = golden_angle * i;
        pts.emplace_back(std::cos(theta) * r, y, std::sin(theta) * r);
    }
    return pts;
}

}  // namespace

extern "C" {

struct ScResultC {
    int status;  // 0=ok, 1=no atoms/partner, 2=coincident atoms, 3=no interface dots, -1=invalid input, -2=oom, -3=error
    double sc;
    double sc_ab;
    double sc_ba;
    double median_distance;
    double mean_distance;
    double trimmed_area;
    int64_t n_dots_a;
    int64_t n_dots_b;
    int64_t n_trimmed_a;
    int64_t n_trimmed_b;
};

ScResultC demotic_compute_sc(
    int n_atoms,
    const double* coords,   // [n_atoms * 3]
    const double* radii,    // [n_atoms]
    const int32_t* mol_ids, // [n_atoms] in {0, 1}
    double rp,
    double dot_density,
    double peripheral_band,
    double separation_cutoff,
    double gaussian_w
) {
    ScResultC res{};
    res.status = 0;
    try {
        if (n_atoms <= 0) {
            res.status = 1;
            return res;
        }
        if (coords == nullptr || radii == nullptr || mol_ids == nullptr) {
            res.status = -1;
            return res;
        }
        if (!std::isfinite(rp) || rp <= 0.0 || rp > kMaxProbeRadius ||
            !std::isfinite(dot_density) || dot_density <= 0.0 || dot_density > kMaxDotDensity ||
            !std::isfinite(peripheral_band) || peripheral_band < 0.0 || peripheral_band > 100.0 ||
            !std::isfinite(separation_cutoff) || separation_cutoff <= 0.0 || separation_cutoff > kMaxSeparationCutoff ||
            !std::isfinite(gaussian_w) || gaussian_w < 0.0) {
            res.status = -1;
            return res;
        }

        std::vector<ScAtom> atoms(static_cast<size_t>(n_atoms));
        std::vector<Vec3> all_pts(static_cast<size_t>(n_atoms));
        double max_rad[2] = {0.0, 0.0};
        int count_mol[2] = {0, 0};

        for (int i = 0; i < n_atoms; ++i) {
            size_t base = static_cast<size_t>(i) * 3;
            Vec3 c(coords[base], coords[base + 1], coords[base + 2]);
            double rad = radii[i];
            if (!is_finite_vec3(c) || !std::isfinite(rad) || rad <= 0.0 || rad > kMaxAtomRadius) {
                res.status = -1;
                return res;
            }
            if (mol_ids[i] != 0 && mol_ids[i] != 1) {
                res.status = -1;
                return res;
            }
            int m = mol_ids[i];
            atoms[i].coor = c;
            atoms[i].radius = rad;
            atoms[i].density = dot_density;
            atoms[i].mol = m;
            atoms[i].natom = i + 1;
            all_pts[i] = c;
            if (rad > max_rad[m]) max_rad[m] = rad;
            count_mol[m]++;
        }

    if (count_mol[0] == 0 || count_mol[1] == 0) {
        res.status = 1;
        return res;
    }

    double radmax = std::max(max_rad[0], max_rad[1]);
    double neighbor_cell = std::max(2.0 * radmax + 2.0 * rp, 4.0);
    SpatialGrid atom_grid(neighbor_cell);
    atom_grid.build(all_pts);

    // Build per-molecule grids for fast burial & attention queries
    std::vector<Vec3> mol_pts[2];
    std::vector<int> mol_orig_idx[2];
    for (int i = 0; i < n_atoms; ++i) {
        mol_pts[atoms[i].mol].push_back(atoms[i].coor);
        mol_orig_idx[atoms[i].mol].push_back(i);
    }

    // 1. Attention classification (Far vs Buried interface region)
    double sep2 = separation_cutoff * separation_cutoff;
    #pragma omp parallel for schedule(dynamic, 32)
    for (int i = 0; i < n_atoms; ++i) {
        int other = 1 - atoms[i].mol;
        bool near_other = false;
        atom_grid.query_radius(atoms[i].coor, separation_cutoff + 1e-6, [&](int j) {
            if (atoms[j].mol != other) return true;
            if (atoms[i].coor.dist2(atoms[j].coor) < sep2) {
                near_other = true;
                return false;
            }
            return true;
        });
        atoms[i].far = !near_other;
    }

    // 2. Intra-molecule neighbor lists (sorted by squared distance) + coincident check
    int coincident_flag = 0;
    #pragma omp parallel for schedule(dynamic, 32)
    for (int i = 0; i < n_atoms; ++i) {
        if (coincident_flag) continue;
        double search_r = atoms[i].radius + max_rad[atoms[i].mol] + 2.0 * rp + 1e-6;
        std::vector<std::pair<double, int>> nbrs;
        atom_grid.query_radius(atoms[i].coor, search_r, [&](int j) {
            if (j == i || atoms[j].mol != atoms[i].mol) return true;
            double d2 = atoms[i].coor.dist2(atoms[j].coor);
            if (d2 <= 1e-4) {
                #pragma omp atomic write
                coincident_flag = 1;
                return false;
            }
            double bridge = atoms[i].radius + atoms[j].radius + 2.0 * rp;
            if (d2 < bridge * bridge) {
                nbrs.emplace_back(d2, j);
            }
            return true;
        });
        std::sort(nbrs.begin(), nbrs.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        atoms[i].neighbors.reserve(nbrs.size());
        for (const auto& pr : nbrs) atoms[i].neighbors.push_back(pr.second);
        if (atoms[i].neighbors.empty() && !atoms[i].far) {
            atoms[i].accessible = true;
        }
    }

    if (coincident_flag) {
        res.status = 2;
        return res;
    }

    // 3. Build probes & toroidal re-entrant surface
    std::vector<ScProbe> probes;
    std::vector<ScDot> dots[2];
    dots[0].reserve(8192);
    dots[1].reserve(8192);

    auto add_dot_vec = [&](std::vector<ScDot>& out, int mol, const Vec3& coor,
                           double area, const Vec3& pcen, int atom_idx) {
        Vec3 outnml = (rp <= 0.0) ? (coor - atoms[atom_idx].coor) : ((pcen - coor) / rp);
        outnml.normalize();
        bool buried = is_dot_buried(
            pcen, 1 - mol, rp, max_rad[1 - mol], atoms, atom_grid
        );
        out.push_back({coor, outnml, area, buried, mol});
    };

    std::vector<Vec3> subs;
    std::vector<Vec3> arc_pts;

    for (int i = 0; i < n_atoms; ++i) {
        if (atoms[i].far) continue;
        double eri = atoms[i].radius + rp;
        const auto& nbrs = atoms[i].neighbors;

        for (int j : nbrs) {
            if (j <= i) continue;
            double erj = atoms[j].radius + rp;
            double dij = atoms[i].coor.dist(atoms[j].coor);
            if (dij <= 1e-12) continue;

            Vec3 uij = (atoms[j].coor - atoms[i].coor) / dij;
            double asym = (eri * eri - erj * erj) / dij;
            Vec3 mid = (atoms[i].coor + atoms[j].coor) * 0.5 + uij * (0.5 * asym);

            double far_term = (eri + erj) * (eri + erj) - dij * dij;
            if (far_term <= 0.0) continue;
            far_term = std::sqrt(far_term);

            double dr = atoms[i].radius - atoms[j].radius;
            double contain_term = dij * dij - dr * dr;
            if (contain_term <= 0.0) continue;
            contain_term = std::sqrt(contain_term);

            double ring_r = 0.5 * far_term * contain_term / dij;
            if (nbrs.size() <= 1) {
                atoms[i].accessible = true;
                atoms[j].accessible = true;
                break;
            }

            // Probe triplets (i, j, k)
            bool made_probe = false;
            for (int k : nbrs) {
                if (k <= j) continue;
                double erk = atoms[k].radius + rp;
                double djk = atoms[j].coor.dist(atoms[k].coor);
                if (djk >= erj + erk) continue;
                double dik = atoms[i].coor.dist(atoms[k].coor);
                if (dik >= eri + erk) continue;
                if (atoms[i].far && atoms[j].far && atoms[k].far) continue;

                Vec3 uik = (atoms[k].coor - atoms[i].coor) / dik;
                double cos_w = std::clamp(uij.dot(uik), -1.0, 1.0);
                double sin_w = std::sin(std::acos(cos_w));
                if (sin_w <= 1e-12) {
                    double dtijk = mid.dist(atoms[k].coor);
                    double rkp2 = erk * erk - ring_r * ring_r;
                    if (dtijk * dtijk < rkp2) break;
                    continue;
                }
                Vec3 axis_n = uij.cross(uik) / sin_w;
                Vec3 perp_t = axis_n.cross(uij);
                double asym_ik = (eri * eri - erk * erk) / dik;
                Vec3 mid_ik = (atoms[i].coor + atoms[k].coor) * 0.5 + uik * (0.5 * asym_ik);
                Vec3 diff = mid_ik - mid;
                double comp_sum = uik.dot(diff);
                Vec3 torus_c = mid + perp_t * (comp_sum / sin_w);
                double h2 = eri * eri - torus_c.dist2(atoms[i].coor);
                if (h2 <= 0.0) continue;
                double h = std::sqrt(h2);

                for (int is0 = 1; is0 <= 2; ++is0) {
                    double sgn = static_cast<double>(3 - 2 * is0);
                    Vec3 pcen = torus_c + axis_n * (h * sgn);
                    bool coll = false;
                    for (int ni : nbrs) {
                        if (ni == j || ni == k) continue;
                        double er_n = atoms[ni].radius + rp;
                        if (pcen.dist2(atoms[ni].coor) <= er_n * er_n) {
                            coll = true;
                            break;
                        }
                    }
                    if (coll) continue;
                    ScProbe pr{};
                    pr.height = h;
                    pr.point = pcen;
                    pr.alt = axis_n * sgn;
                    if (sgn > 0.0) {
                        pr.a[0] = i; pr.a[1] = j; pr.a[2] = k;
                    } else {
                        pr.a[0] = j; pr.a[1] = i; pr.a[2] = k;
                    }
                    probes.push_back(pr);
                    made_probe = true;
                }
            }
            if (made_probe) {
                atoms[i].accessible = true;
                atoms[j].accessible = true;
            }

            // Toroidal saddle surface
            if ((!atoms[i].far || !atoms[j].far) && rp > 0.0) {
                double dens = 0.5 * (atoms[i].density + atoms[j].density);
                double rci = ring_r * atoms[i].radius / eri;
                double rcj = ring_r * atoms[j].radius / erj;
                double belt = std::max(0.0, ring_r - rp);
                double mean_r = 0.25 * (rci + 2.0 * belt + rcj);
                double ecc = mean_r / ring_r;
                double eff_dens = ecc * ecc * dens;

                double ts = sample_circle(mid, ring_r, uij, eff_dens, subs);
                if (subs.empty()) continue;

                bool has_point_cusp = std::abs(asym) < dij;
                double cusp_term = rp * rp - ring_r * ring_r;
                bool has_cusp = (cusp_term > 0.0) && has_point_cusp;
                double cusp_sqrt = has_cusp ? std::sqrt(cusp_term) : 0.0;

                for (const Vec3& rpnt : subs) {
                    bool tooclose = false;
                    for (int ni : nbrs) {
                        if (ni == j) continue;
                        double er_n = atoms[ni].radius + rp;
                        if (rpnt.dist2(atoms[ni].coor) < er_n * er_n) {
                            tooclose = true;
                            break;
                        }
                    }
                    if (tooclose) continue;

                    atoms[i].accessible = true;
                    atoms[j].accessible = true;

                    Vec3 vpi = (atoms[i].coor - rpnt) / eri;
                    Vec3 vpj = (atoms[j].coor - rpnt) / erj;
                    Vec3 taxis = vpi.cross(vpj);
                    if (!taxis.normalize()) continue;

                    Vec3 arc_end_i, arc_end_j;
                    if (has_cusp) {
                        // Exact Connolly (1983) cusp points on both halves of self-intersecting torus
                        Vec3 qij = mid - uij * cusp_sqrt;
                        Vec3 qjk = mid + uij * cusp_sqrt;
                        arc_end_i = (qij - rpnt) / rp;
                        arc_end_j = (qjk - rpnt) / rp;
                        arc_end_i.normalize();
                        arc_end_j.normalize();
                    } else {
                        Vec3 pq = vpi + vpj;
                        if (!pq.normalize()) continue;
                        arc_end_i = pq;
                        arc_end_j = pq;
                    }

                    double d1 = arc_end_i.dot(vpi);
                    if (!atoms[i].far && d1 > -0.999999 && d1 < 0.999999) {
                        double ps = sample_arc(rpnt, rp, taxis, dens, vpi, arc_end_i, arc_pts);
                        for (const Vec3& pt : arc_pts) {
                            double area = ps * ts * dist_point_to_line(mid, uij, pt) / ring_r;
                            add_dot_vec(dots[atoms[i].mol], atoms[i].mol, pt, area, rpnt, i);
                        }
                    }
                    double d2 = arc_end_j.dot(vpj);
                    if (!atoms[j].far && d2 > -0.999999 && d2 < 0.999999) {
                        double ps = sample_arc(rpnt, rp, taxis, dens, arc_end_j, vpj, arc_pts);
                        for (const Vec3& pt : arc_pts) {
                            double area = ps * ts * dist_point_to_line(mid, uij, pt) / ring_r;
                            add_dot_vec(dots[atoms[j].mol], atoms[j].mol, pt, area, rpnt, j);
                        }
                    }
                }
            }
        }
    }

    // 4. Convex contact surface (OpenMP parallel across atoms)
    std::vector<std::vector<ScDot>> contact_buf0(n_atoms);
    std::vector<std::vector<ScDot>> contact_buf1(n_atoms);

    #pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < n_atoms; ++i) {
        if (atoms[i].far || !atoms[i].accessible) continue;
        const auto& nbrs = atoms[i].neighbors;
        Vec3 north(0.0, 0.0, 1.0);
        Vec3 south(0.0, 0.0, -1.0);
        Vec3 eq(1.0, 0.0, 0.0);
        double ri = atoms[i].radius;
        double eri = ri + rp;

        if (!nbrs.empty()) {
            const ScAtom& nb = atoms[nbrs[0]];
            north = atoms[i].coor - nb.coor;
            if (!north.normalize()) continue;
            Vec3 tmp(
                north.y * north.y + north.z * north.z,
                north.x * north.x + north.z * north.z,
                north.x * north.x + north.y * north.y
            );
            if (!tmp.normalize() || std::abs(tmp.dot(north)) > 0.99) {
                tmp = Vec3(1.0, 0.0, 0.0);
                if (std::abs(tmp.dot(north)) > 0.99) tmp = Vec3(0.0, 1.0, 0.0);
            }
            eq = north.cross(tmp);
            eq.normalize();

            double rj = nb.radius;
            double erj = rj + rp;
            double dij = atoms[i].coor.dist(nb.coor);
            if (dij <= 1e-12) continue;
            Vec3 uij = (nb.coor - atoms[i].coor) / dij;
            double asym = (eri * eri - erj * erj) / dij;
            Vec3 mid = (atoms[i].coor + nb.coor) * 0.5 + uij * (0.5 * asym);
            double ft = (eri + erj) * (eri + erj) - dij * dij;
            double ct = dij * dij - (ri - rj) * (ri - rj);
            if (ft <= 0.0 || ct <= 0.0) continue;
            double ring_r = 0.5 * std::sqrt(ft) * std::sqrt(ct) / dij;
            Vec3 ring_p = mid + eq.cross(north) * ring_r;
            south = (ring_p - atoms[i].coor) / eri;
            if (north.cross(south).dot(eq) <= 0.0) continue;
        }

        std::vector<Vec3> lats, cpts;
        double cs = sample_arc(Vec3(0, 0, 0), ri, eq, atoms[i].density, north, south, lats);
        if (lats.empty()) continue;

        auto& out_vec = (atoms[i].mol == 0) ? contact_buf0[i] : contact_buf1[i];
        for (const Vec3& ilat : lats) {
            double dt = ilat.dot(north);
            Vec3 cen = atoms[i].coor + north * dt;
            double r2 = ri * ri - dt * dt;
            if (r2 <= 0.0) continue;
            double rad = std::sqrt(r2);
            double ps = sample_circle(cen, rad, north, atoms[i].density, cpts);
            if (cpts.empty()) continue;
            double area = ps * cs;
            for (const Vec3& pt : cpts) {
                Vec3 pcen = atoms[i].coor + (pt - atoms[i].coor) * (eri / ri);
                bool coll = false;
                for (size_t k = 1; k < nbrs.size(); ++k) {
                    const ScAtom& a = atoms[nbrs[k]];
                    double era = a.radius + rp;
                    if (pcen.dist2(a.coor) <= era * era) {
                        coll = true;
                        break;
                    }
                }
                if (coll) continue;
                add_dot_vec(out_vec, atoms[i].mol, pt, area, pcen, i);
            }
        }
    }

    for (int i = 0; i < n_atoms; ++i) {
        dots[0].insert(dots[0].end(), contact_buf0[i].begin(), contact_buf0[i].end());
        dots[1].insert(dots[1].end(), contact_buf1[i].begin(), contact_buf1[i].end());
    }

    // 5. Concave spherical triangle surface (OpenMP parallel across probes)
    if (rp > 0.0 && !probes.empty()) {
        std::vector<int> lowprobs;
        for (int idx = 0; idx < static_cast<int>(probes.size()); ++idx) {
            if (probes[idx].height < rp) lowprobs.push_back(idx);
        }

        int n_probes = static_cast<int>(probes.size());
        std::vector<std::vector<ScDot>> conc_buf0(n_probes);
        std::vector<std::vector<ScDot>> conc_buf1(n_probes);
        double rp2 = rp * rp;

        #pragma omp parallel for schedule(dynamic, 32)
        for (int i = 0; i < n_probes; ++i) {
            const ScProbe& pr = probes[i];
            int a0 = pr.a[0], a1 = pr.a[1], a2 = pr.a[2];
            if (atoms[a0].far && atoms[a1].far && atoms[a2].far) continue;

            Vec3 pijk = pr.point;
            Vec3 uijk = pr.alt;
            double hijk = pr.height;
            double dens = (atoms[a0].density + atoms[a1].density + atoms[a2].density) / 3.0;

            std::vector<int> nears;
            if (hijk < rp) {
                for (int lp : lowprobs) {
                    if (lp == i) continue;
                    if (pijk.dist2(probes[lp].point) <= 4.0 * rp2) nears.push_back(lp);
                }
            }

            Vec3 vp[3];
            for (int k = 0; k < 3; ++k) {
                vp[k] = atoms[pr.a[k]].coor - pijk;
                vp[k].normalize();
            }
            Vec3 vecs[3];
            vecs[0] = vp[0].cross(vp[1]); vecs[0].normalize();
            vecs[1] = vp[1].cross(vp[2]); vecs[1].normalize();
            vecs[2] = vp[2].cross(vp[0]); vecs[2].normalize();

            double dm = -2.0;
            int mm = 0;
            for (int k = 0; k < 3; ++k) {
                double dt = uijk.dot(vp[k]);
                if (dt > dm) { dm = dt; mm = k; }
            }
            Vec3 south = uijk * -1.0;
            Vec3 arc_axis = vp[mm].cross(south);
            if (!arc_axis.normalize()) continue;

            std::vector<Vec3> lats, cpts;
            double cs = sample_arc(Vec3(0, 0, 0), rp, arc_axis, dens, vp[mm], south, lats);
            if (lats.empty()) continue;

            for (const Vec3& ilat : lats) {
                double dt = ilat.dot(south);
                Vec3 cen = south * dt;
                double r2 = rp2 - dt * dt;
                if (r2 <= 0.0) continue;
                double rad = std::sqrt(r2);
                double ps = sample_circle(cen, rad, south, dens, cpts);
                if (cpts.empty()) continue;
                double area = ps * cs;
                for (const Vec3& rel : cpts) {
                    if (rel.dot(vecs[0]) >= 0.0 || rel.dot(vecs[1]) >= 0.0 || rel.dot(vecs[2]) >= 0.0) {
                        continue;
                    }
                    Vec3 pt = rel + pijk;
                    if (hijk < rp && !nears.empty()) {
                        bool coll = false;
                        for (int np : nears) {
                            if (pt.dist2(probes[np].point) < rp2) {
                                coll = true;
                                break;
                            }
                        }
                        if (coll) continue;
                    }
                    int mc = 0;
                    double dmin = 2.0 * rp + 100.0;
                    for (int kk = 0; kk < 3; ++kk) {
                        double d = pt.dist(atoms[pr.a[kk]].coor) - atoms[pr.a[kk]].radius;
                        if (d < dmin) { dmin = d; mc = kk; }
                    }
                    int aidx = pr.a[mc];
                    int mol = atoms[aidx].mol;
                    auto& out_vec = (mol == 0) ? conc_buf0[i] : conc_buf1[i];
                    add_dot_vec(out_vec, mol, pt, area, pijk, aidx);
                }
            }
        }

        for (int i = 0; i < n_probes; ++i) {
            dots[0].insert(dots[0].end(), conc_buf0[i].begin(), conc_buf0[i].end());
            dots[1].insert(dots[1].end(), conc_buf1[i].begin(), conc_buf1[i].end());
        }
    }

    res.n_dots_a = static_cast<int64_t>(dots[0].size());
    res.n_dots_b = static_cast<int64_t>(dots[1].size());
    if (dots[0].empty() || dots[1].empty()) {
        res.status = 3;
        return res;
    }

    // 6. Peripheral band trimming (1.5 A) via spatial hash grid over unburied dots
    std::vector<ScDot> trimmed[2];
    double area_sum[2] = {0.0, 0.0};
    double band2 = peripheral_band * peripheral_band;

    for (int m = 0; m < 2; ++m) {
        std::vector<Vec3> unburied_pts;
        unburied_pts.reserve(dots[m].size());
        for (const auto& d : dots[m]) {
            if (!d.buried) unburied_pts.push_back(d.coor);
        }
        SpatialGrid unburied_grid(std::max(peripheral_band, 1.0));
        unburied_grid.build(unburied_pts);

        std::vector<uint8_t> keep(dots[m].size(), 0);
        #pragma omp parallel for schedule(dynamic, 256)
        for (int idx = 0; idx < static_cast<int>(dots[m].size()); ++idx) {
            if (!dots[m][idx].buried) continue;
            bool near_unburied = false;
            unburied_grid.query_radius(dots[m][idx].coor, peripheral_band + 1e-6, [&](int uidx) {
                if (dots[m][idx].coor.dist2(unburied_pts[uidx]) <= band2) {
                    near_unburied = true;
                    return false;
                }
                return true;
            });
            if (!near_unburied) keep[idx] = 1;
        }

        for (size_t idx = 0; idx < dots[m].size(); ++idx) {
            if (keep[idx]) {
                trimmed[m].push_back(dots[m][idx]);
                area_sum[m] += dots[m][idx].area;
            }
        }
    }

    res.n_trimmed_a = static_cast<int64_t>(trimmed[0].size());
    res.n_trimmed_b = static_cast<int64_t>(trimmed[1].size());
    res.trimmed_area = area_sum[0] + area_sum[1];

    if (trimmed[0].empty() || trimmed[1].empty()) {
        res.status = 3;
        return res;
    }

    // 7. Nearest-neighbor Lawrence & Colman (1993) directional S(A->B) and S(B->A)
    double s_med[2] = {0.0, 0.0};
    double d_med[2] = {0.0, 0.0};
    double d_mean[2] = {0.0, 0.0};

    for (int my = 0; my < 2; ++my) {
        int their = 1 - my;
        std::vector<Vec3> their_pts;
        their_pts.reserve(trimmed[their].size());
        for (const auto& d : trimmed[their]) their_pts.push_back(d.coor);
        SpatialGrid their_grid(1.5);
        their_grid.build(their_pts);

        int n_my = static_cast<int>(trimmed[my].size());
        std::vector<double> scores(n_my, 0.0);
        std::vector<double> dists(n_my, 0.0);

        #pragma omp parallel for schedule(dynamic, 128)
        for (int idx = 0; idx < n_my; ++idx) {
            const ScDot& d1 = trimmed[my][idx];
            double d2 = 0.0;
            int nn = their_grid.nearest(d1.coor, their_pts, d2);
            if (nn >= 0) {
                const ScDot& d2_dot = trimmed[their][nn];
                double dist = std::sqrt(d2);
                double dot_n = d1.outnml.dot(d2_dot.outnml);
                double val = -dot_n * std::exp(-gaussian_w * d2);
                val = std::clamp(val, -0.999, 0.999);
                scores[idx] = val;
                dists[idx] = dist;
            }
        }

        double sum_d = 0.0;
        for (double v : dists) sum_d += v;
        d_mean[my] = sum_d / static_cast<double>(n_my);
        d_med[my] = compute_median(dists);
        s_med[my] = compute_median(scores);
    }

    res.sc_ab = s_med[0];
    res.sc_ba = s_med[1];
    res.sc = 0.5 * (s_med[0] + s_med[1]);
    res.median_distance = 0.5 * (d_med[0] + d_med[1]);
    res.mean_distance = 0.5 * (d_mean[0] + d_mean[1]);
    return res;
    } catch (const std::bad_alloc&) {
        res = ScResultC{};
        res.status = -2;
        return res;
    } catch (...) {
        res = ScResultC{};
        res.status = -3;
        return res;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Multi-Probe SASA & Local Packing Quality
// ---------------------------------------------------------------------------
// Computes per-atom SASA across an array of probe radii using golden-spiral
// spherical quadrature accelerated with a 3D spatial hash grid and OpenMP.
// Output matrix `out_sasa_frac` has shape [n_atoms * n_probes] storing the
// accessible surface fraction in [0, 1] for atom i at probe radius p.
// Returns 0 on success, -1 on invalid inputs, -2 on bad_alloc, -3 on error.
int demotic_multiprobe_sasa_fraction(
    int n_atoms,
    const double* coords,
    const double* radii,
    int n_probes,
    const double* probe_radii,
    int n_sphere_pts,
    double* out_sasa_frac  // [n_atoms * n_probes]
) {
    try {
        if (n_atoms < 0 || n_probes < 0 || n_probes > kMaxNProbes || n_sphere_pts <= 0 || n_sphere_pts > kMaxSpherePts) {
            return -1;
        }
        if (n_atoms == 0 || n_probes == 0) {
            return 0;
        }
        if (coords == nullptr || radii == nullptr || probe_radii == nullptr || out_sasa_frac == nullptr) {
            return -1;
        }

        std::vector<Vec3> pts(static_cast<size_t>(n_atoms));
        double max_rad = 0.0;
        for (int i = 0; i < n_atoms; ++i) {
            size_t base = static_cast<size_t>(i) * 3;
            Vec3 c(coords[base], coords[base + 1], coords[base + 2]);
            double rad = radii[i];
            if (!is_finite_vec3(c) || !std::isfinite(rad) || rad <= 0.0 || rad > kMaxAtomRadius) {
                return -1;
            }
            pts[i] = c;
            if (rad > max_rad) max_rad = rad;
        }

        double max_probe = 0.0;
        for (int p = 0; p < n_probes; ++p) {
            double pr = probe_radii[p];
            if (!std::isfinite(pr) || pr < 0.0 || pr > kMaxProbeRadius) {
                return -1;
            }
            if (pr > max_probe) max_probe = pr;
        }

        std::vector<Vec3> unit_sphere = fibonacci_sphere(n_sphere_pts);
        SpatialGrid grid(std::max(2.0 * (max_rad + max_probe), 4.0));
        grid.build(pts);

        // Precompute neighbors for largest probe radius (monotone superset for smaller probes)
        std::vector<std::vector<int>> max_nbrs(static_cast<size_t>(n_atoms));
        int omp_err = 0;
        #pragma omp parallel for schedule(dynamic, 32)
        for (int i = 0; i < n_atoms; ++i) {
            if (omp_err) continue;
            try {
                double search_r = radii[i] + max_rad + 2.0 * max_probe + 1e-6;
                grid.query_radius(pts[i], search_r, [&](int j) {
                    if (j == i) return true;
                    double sum_r = radii[i] + radii[j] + 2.0 * max_probe;
                    if (pts[i].dist2(pts[j]) < sum_r * sum_r) {
                        max_nbrs[i].push_back(j);
                    }
                    return true;
                });
            } catch (...) {
                #pragma omp atomic write
                omp_err = 1;
            }
        }
        if (omp_err) return -2;

        const double inv_n = 1.0 / static_cast<double>(n_sphere_pts);
        const size_t n_probes_sz = static_cast<size_t>(n_probes);

        #pragma omp parallel for schedule(dynamic, 16)
        for (int i = 0; i < n_atoms; ++i) {
            if (omp_err) continue;
            try {
                const Vec3 ci = pts[i];
                const double ri = radii[i];
                const auto& nbrs = max_nbrs[i];
                const size_t row_off = static_cast<size_t>(i) * n_probes_sz;

                for (int p = 0; p < n_probes; ++p) {
                    const double rp = probe_radii[p];
                    const double eri = ri + rp;

                    // Filter relevant neighbors for this probe radius
                    std::vector<std::pair<int, double>> active;
                    active.reserve(nbrs.size());
                    for (int j : nbrs) {
                        double erj = radii[j] + rp;
                        double cut = eri + erj;
                        if (ci.dist2(pts[j]) < cut * cut) {
                            active.emplace_back(j, erj * erj);
                        }
                    }

                    if (active.empty()) {
                        out_sasa_frac[row_off + static_cast<size_t>(p)] = 1.0;
                        continue;
                    }

                    int exposed = 0;
                    int last_blocker = 0;  // cache last occluding neighbor for fast rejection
                    for (int s = 0; s < n_sphere_pts; ++s) {
                        Vec3 sp = ci + unit_sphere[s] * eri;
                        bool occluded = false;

                        // Check cached blocker first
                        if (last_blocker < static_cast<int>(active.size())) {
                            const auto& lb = active[last_blocker];
                            if (sp.dist2(pts[lb.first]) < lb.second) {
                                occluded = true;
                            }
                        }
                        if (!occluded) {
                            for (int k = 0; k < static_cast<int>(active.size()); ++k) {
                                if (k == last_blocker) continue;
                                const auto& nb = active[k];
                                if (sp.dist2(pts[nb.first]) < nb.second) {
                                    occluded = true;
                                    last_blocker = k;
                                    break;
                                }
                            }
                        }
                        if (!occluded) exposed++;
                    }
                    out_sasa_frac[row_off + static_cast<size_t>(p)] = static_cast<double>(exposed) * inv_n;
                }
            } catch (...) {
                #pragma omp atomic write
                omp_err = 1;
            }
        }
        return omp_err ? -2 : 0;
    } catch (const std::bad_alloc&) {
        return -2;
    } catch (...) {
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Exact MolProbity-Style All-Atom Clashscore
// ---------------------------------------------------------------------------
// Excludes covalently bonded 1-2, 1-3, 1-4 pairs provided via CSR adjacency
// (`excl_indptr`, `excl_indices`). Applies MolProbity H-bond overlap allowance
// (`hbond_allowance`, default 0.60 A) when one atom is a polar H and the other
// is an H-bond acceptor (N/O/S).

struct ClashResultC {
    int status;  // 0=ok, -1=invalid input, -2=oom, -3=error
    int64_t n_clashes;
    double clashscore;
    double max_overlap;
};

ClashResultC demotic_compute_clashscore(
    int n_atoms,
    const double* coords,
    const double* vdw_radii,
    const uint8_t* is_polar_h,
    const uint8_t* is_acceptor,
    const int32_t* excl_indptr,   // [n_atoms + 1]
    int64_t n_excl_indices,
    const int32_t* excl_indices,  // sorted excluded neighbor indices per atom
    double clash_cutoff,          // 0.40 A (MolProbity standard)
    double hbond_allowance,       // 0.60 A (MolProbity H-bond allowance)
    int max_out_pairs,
    int32_t* out_pair_i,
    int32_t* out_pair_j,
    double* out_overlap
) {
    ClashResultC res{};
    res.status = 0;
    try {
        if (n_atoms < 0 || n_excl_indices < 0 || max_out_pairs < 0 ||
            !std::isfinite(clash_cutoff) || clash_cutoff < 0.0 ||
            !std::isfinite(hbond_allowance) || hbond_allowance < 0.0) {
            res.status = -1;
            return res;
        }
        if (n_atoms <= 1) {
            return res;
        }
        if (coords == nullptr || vdw_radii == nullptr || is_polar_h == nullptr ||
            is_acceptor == nullptr || excl_indptr == nullptr) {
            res.status = -1;
            return res;
        }
        if (n_excl_indices > 0 && excl_indices == nullptr) {
            res.status = -1;
            return res;
        }
        if (max_out_pairs > 0 && (out_pair_i == nullptr || out_pair_j == nullptr || out_overlap == nullptr)) {
            res.status = -1;
            return res;
        }
        if (excl_indptr[0] < 0) {
            res.status = -1;
            return res;
        }
        for (int i = 0; i < n_atoms; ++i) {
            if (excl_indptr[i] > excl_indptr[i + 1] || excl_indptr[i + 1] > n_excl_indices) {
                res.status = -1;
                return res;
            }
            if (!std::is_sorted(excl_indices + excl_indptr[i], excl_indices + excl_indptr[i + 1])) {
                res.status = -1;
                return res;
            }
        }

        std::vector<Vec3> pts(static_cast<size_t>(n_atoms));
        double max_r = 0.0;
        for (int i = 0; i < n_atoms; ++i) {
            size_t base = static_cast<size_t>(i) * 3;
            Vec3 c(coords[base], coords[base + 1], coords[base + 2]);
            double rad = vdw_radii[i];
            if (!is_finite_vec3(c) || !std::isfinite(rad) || rad <= 0.0 || rad > kMaxAtomRadius) {
                res.status = -1;
                return res;
            }
            pts[i] = c;
            if (rad > max_r) max_r = rad;
        }

        double search_max = 2.0 * max_r - clash_cutoff + 0.05;
        SpatialGrid grid(std::max(search_max, 2.5));
        grid.build(pts);

        struct PairClash {
            int32_t i;
            int32_t j;
            double ov;
        };

        std::vector<std::vector<PairClash>> per_atom(static_cast<size_t>(n_atoms));
        int omp_err = 0;

        #pragma omp parallel for schedule(dynamic, 64)
        for (int i = 0; i < n_atoms; ++i) {
            if (omp_err) continue;
            try {
                double r_i = vdw_radii[i];
                double r_query = r_i + max_r - clash_cutoff + 1e-6;
                if (r_query <= 0.0) continue;

                const int32_t ex_begin = excl_indptr[i];
                const int32_t ex_end = excl_indptr[i + 1];

                grid.query_radius(pts[i], r_query, [&](int j) {
                    if (j <= i) return true;

                    // Binary search in sorted exclusion list (1-2, 1-3, 1-4 covalent pairs)
                    if (ex_end > ex_begin &&
                        std::binary_search(excl_indices + ex_begin, excl_indices + ex_end, j)) {
                        return true;
                    }

                    double sum_r = r_i + vdw_radii[j];
                    bool hb_pair = (is_polar_h[i] && is_acceptor[j]) || (is_polar_h[j] && is_acceptor[i]);
                    double effective_cut = hb_pair ? (clash_cutoff + hbond_allowance) : clash_cutoff;
                    double thresh = sum_r - effective_cut;
                    if (thresh <= 0.0) return true;

                    double d2 = pts[i].dist2(pts[j]);
                    if (d2 <= thresh * thresh) {
                        double ov = sum_r - std::sqrt(d2);
                        double adj_ov = hb_pair ? (ov - hbond_allowance) : ov;
                        if (adj_ov >= clash_cutoff) {
                            per_atom[i].push_back({i, j, adj_ov});
                        }
                    }
                    return true;
                });
            } catch (...) {
                #pragma omp atomic write
                omp_err = 1;
            }
        }
        if (omp_err) {
            res.status = -2;
            return res;
        }

        std::vector<PairClash> all_clashes;
        double max_ov = 0.0;
        for (int i = 0; i < n_atoms; ++i) {
            for (const auto& c : per_atom[i]) {
                if (c.ov > max_ov) max_ov = c.ov;
                all_clashes.push_back(c);
            }
        }

        // Sort worst clashes first for deterministic reporting
        std::sort(all_clashes.begin(), all_clashes.end(), [](const PairClash& a, const PairClash& b) {
            if (a.ov != b.ov) return a.ov > b.ov;
            if (a.i != b.i) return a.i < b.i;
            return a.j < b.j;
        });

        res.n_clashes = static_cast<int64_t>(all_clashes.size());
        res.clashscore = (static_cast<double>(res.n_clashes) / static_cast<double>(n_atoms)) * 1000.0;
        res.max_overlap = max_ov;

        int n_copy = std::min(max_out_pairs, static_cast<int>(all_clashes.size()));
        for (int k = 0; k < n_copy; ++k) {
            out_pair_i[k] = all_clashes[k].i;
            out_pair_j[k] = all_clashes[k].j;
            out_overlap[k] = all_clashes[k].ov;
        }

        return res;
    } catch (const std::bad_alloc&) {
        res = ClashResultC{};
        res.status = -2;
        return res;
    } catch (...) {
        res = ClashResultC{};
        res.status = -3;
        return res;
    }
}

// ---------------------------------------------------------------------------
// Batched Multi-Pose Parallel Kernels (GIL-free outer OpenMP across complexes)
// ---------------------------------------------------------------------------
int demotic_compute_sc_batch(
    int n_poses,
    const int64_t* pose_offsets,  // [n_poses + 1]
    const double* coords,         // [total_atoms * 3]
    const double* radii,          // [total_atoms]
    const int32_t* mol_ids,       // [total_atoms]
    double rp,
    double dot_density,
    double peripheral_band,
    double separation_cutoff,
    double gaussian_w,
    ScResultC* out_results        // [n_poses]
) {
    try {
        if (n_poses < 0) return -1;
        if (n_poses == 0) return 0;
        if (pose_offsets == nullptr || coords == nullptr || radii == nullptr ||
            mol_ids == nullptr || out_results == nullptr) {
            return -1;
        }
        if (pose_offsets[0] != 0) return -1;
        for (int b = 0; b < n_poses; ++b) {
            if (pose_offsets[b + 1] < pose_offsets[b]) return -1;
        }
        if (n_poses == 1) {
            int64_t start = pose_offsets[0];
            int64_t count = pose_offsets[1] - start;
            if (count > std::numeric_limits<int>::max()) return -1;
            out_results[0] = demotic_compute_sc(
                static_cast<int>(count),
                coords + static_cast<size_t>(start) * 3,
                radii + static_cast<size_t>(start),
                mol_ids + static_cast<size_t>(start),
                rp,
                dot_density,
                peripheral_band,
                separation_cutoff,
                gaussian_w
            );
            return (out_results[0].status < 0) ? out_results[0].status : 0;
        }

        int batch_status = 0;
        #pragma omp parallel for schedule(dynamic, 1)
        for (int b = 0; b < n_poses; ++b) {
            int64_t start = pose_offsets[b];
            int64_t count = pose_offsets[b + 1] - start;
            if (count > std::numeric_limits<int>::max()) {
                out_results[b] = ScResultC{};
                out_results[b].status = -1;
                #pragma omp atomic write
                batch_status = -1;
                continue;
            }
            out_results[b] = demotic_compute_sc(
                static_cast<int>(count),
                coords + static_cast<size_t>(start) * 3,
                radii + static_cast<size_t>(start),
                mol_ids + static_cast<size_t>(start),
                rp,
                dot_density,
                peripheral_band,
                separation_cutoff,
                gaussian_w
            );
            if (out_results[b].status < 0) {
                #pragma omp atomic write
                batch_status = out_results[b].status;
            }
        }
        return batch_status;
    } catch (const std::bad_alloc&) {
        return -2;
    } catch (...) {
        return -3;
    }
}

int demotic_multiprobe_sasa_fraction_batch(
    int n_poses,
    const int64_t* pose_offsets,  // [n_poses + 1]
    const double* coords,         // [total_atoms * 3]
    const double* radii,          // [total_atoms]
    int n_probes,
    const double* probe_radii,
    int n_sphere_pts,
    double* out_sasa_frac         // [total_atoms * n_probes]
) {
    try {
        if (n_poses < 0 || n_probes < 0 || n_sphere_pts <= 0 || n_sphere_pts > kMaxSpherePts) {
            return -1;
        }
        if (n_poses == 0 || n_probes == 0) return 0;
        if (pose_offsets == nullptr || coords == nullptr || radii == nullptr ||
            probe_radii == nullptr || out_sasa_frac == nullptr) {
            return -1;
        }
        if (pose_offsets[0] != 0) return -1;
        for (int b = 0; b < n_poses; ++b) {
            if (pose_offsets[b + 1] < pose_offsets[b]) return -1;
        }
        if (n_poses == 1) {
            int64_t start = pose_offsets[0];
            int64_t count = pose_offsets[1] - start;
            if (count > std::numeric_limits<int>::max()) return -1;
            return demotic_multiprobe_sasa_fraction(
                static_cast<int>(count),
                coords + static_cast<size_t>(start) * 3,
                radii + static_cast<size_t>(start),
                n_probes,
                probe_radii,
                n_sphere_pts,
                out_sasa_frac + static_cast<size_t>(start) * static_cast<size_t>(n_probes)
            );
        }

        int batch_status = 0;
        #pragma omp parallel for schedule(dynamic, 1)
        for (int b = 0; b < n_poses; ++b) {
            int64_t start = pose_offsets[b];
            int64_t count = pose_offsets[b + 1] - start;
            if (count > std::numeric_limits<int>::max()) {
                #pragma omp atomic write
                batch_status = -1;
                continue;
            }
            int st = demotic_multiprobe_sasa_fraction(
                static_cast<int>(count),
                coords + static_cast<size_t>(start) * 3,
                radii + static_cast<size_t>(start),
                n_probes,
                probe_radii,
                n_sphere_pts,
                out_sasa_frac + static_cast<size_t>(start) * static_cast<size_t>(n_probes)
            );
            if (st != 0) {
                #pragma omp atomic write
                batch_status = st;
            }
        }
        return batch_status;
    } catch (const std::bad_alloc&) {
        return -2;
    } catch (...) {
        return -3;
    }
}

}  // extern "C"
