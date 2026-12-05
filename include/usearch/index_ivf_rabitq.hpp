// guardamos un código de un bit por coordenada y el original para verificar la distancia
#pragma once

#include <usearch/index_plugins.hpp>

#include <array>
#include <numeric>
#include <random>
#include <set>
#include <vector>

namespace unum {
namespace usearch {

enum class ivf_rotation_t { qr_k, fwht_k };

namespace ivf_rabitq_detail {

template <typename function_at> bool try_allocate(function_at&& function) {
#if defined(__cpp_exceptions) || defined(__EXCEPTIONS)
    try {
        function();
    } catch (std::bad_alloc const&) {
        return false;
    } catch (std::length_error const&) {
        return false;
    }
#else
    function();
#endif
    return true;
}

template <typename key_at, typename = void> struct key_order_gt {
    static constexpr bool supported = false;
    bool operator()(key_at const&, key_at const&) const noexcept { return false; }
};

template <typename key_at>
struct key_order_gt<key_at, decltype(void(bool(std::declval<key_at const&>() < std::declval<key_at const&>())))> {
    static constexpr bool supported = true;
    bool operator()(key_at const& a, key_at const& b) const noexcept { return a < b; }
};

inline bool finite_row(float const* row, std::size_t dimensions) noexcept {
    for (std::size_t i = 0; i != dimensions; ++i)
        if (!std::isfinite(row[i]))
            return false;
    return true;
}

// sumamos en el mismo orden que fuerza bruta para que los bits de la distancia coincidan
inline float l2sq_accumulate(float const* a, float const* b, std::size_t dimensions, float sum) noexcept {
    for (std::size_t i = 0; i != dimensions; ++i) {
        float const delta = a[i] - b[i];
        sum += delta * delta;
    }
    return sum;
}

inline float l2sq(float const* a, float const* b, std::size_t dimensions) noexcept {
    return l2sq_accumulate(a, b, dimensions, 0.0f);
}

// dejamos la rotación qr para poder volver a armar los modelos del formato v1
enum class qr_status_t { success, singular, nonfinite };

inline qr_status_t householder_qr(double* r, double* q, std::size_t d, double* v, double* products) noexcept {
    std::fill_n(q, d * d, 0.0);
    for (std::size_t i = 0; i != d; ++i)
        q[i * d + i] = 1.0;

    for (std::size_t k = 0; k != d; ++k) {
        double norm_sq = 0;
        for (std::size_t i = k; i != d; ++i) {
            v[i] = r[i * d + k];
            norm_sq += v[i] * v[i];
        }
        if (!std::isfinite(norm_sq))
            return qr_status_t::nonfinite;
        double const beta = -std::copysign(std::sqrt(norm_sq), v[k]);
        v[k] -= beta;
        double vv = 0;
        for (std::size_t i = k; i != d; ++i)
            vv += v[i] * v[i];
        if (!std::isfinite(vv))
            return qr_status_t::nonfinite;
        if (beta == 0 || vv == 0)
            return qr_status_t::singular;

        // ojo con el orden de las sumas por columna, de eso depende que salga el mismo modelo
        std::fill(products + k, products + d, 0.0);
        for (std::size_t i = k; i != d; ++i)
            for (std::size_t j = k; j != d; ++j)
                products[j] += v[i] * r[i * d + j];
        for (std::size_t j = k; j != d; ++j)
            products[j] *= 2.0 / vv;
        for (std::size_t i = k; i != d; ++i)
            for (std::size_t j = k; j != d; ++j)
                r[i * d + j] -= v[i] * products[j];

        for (std::size_t i = 0; i != d; ++i) {
            double* row = q + i * d;
            double dot = 0;
            for (std::size_t j = k; j != d; ++j)
                dot += row[j] * v[j];
            dot *= 2.0 / vv;
            for (std::size_t j = k; j != d; ++j)
                row[j] -= dot * v[j];
        }
    }
    for (std::size_t j = 0; j != d; ++j) {
        double const diagonal = r[j * d + j];
        if (!std::isfinite(diagonal))
            return qr_status_t::nonfinite;
        if (diagonal == 0)
            return qr_status_t::singular;
        if (diagonal < 0)
            for (std::size_t i = 0; i != d; ++i)
                q[i * d + j] = -q[i * d + j];
    }
    return std::all_of(q, q + d * d, [](double x) { return std::isfinite(x); }) ? qr_status_t::success
                                                                              : qr_status_t::nonfinite;
}

inline bool generate_rotation(std::size_t d, std::uint32_t seed, std::vector<double>& rotation) {
    constexpr double two_pi = 6.283185307179586476925286766559;
    constexpr double range32 = 4294967296.0;
    std::mt19937 rng(seed);
    std::vector<double> gaussian(rotation.size()), v(d), products(d);
    for (;;) {
        for (std::size_t i = 0; i < gaussian.size();) {
            double const u1 = (double(rng()) + 0.5) / range32;
            double const u2 = (double(rng()) + 0.5) / range32;
            double const h = std::sqrt(-2.0 * std::log(u1));
            gaussian[i++] = h * std::cos(two_pi * u2);
            if (i != gaussian.size())
                gaussian[i++] = h * std::sin(two_pi * u2);
        }
        auto status = householder_qr(gaussian.data(), rotation.data(), d, v.data(), products.data());
        if (status != qr_status_t::singular)
            return status == qr_status_t::success;
    }
}

inline void rotate(double const* matrix, double const* input, std::size_t d, double* output) noexcept {
    for (std::size_t i = 0; i != d; ++i) {
        double const* row = matrix + i * d;
        double sum = 0;
        for (std::size_t j = 0; j != d; ++j)
            sum += row[j] * input[j];
        output[i] = sum;
    }
}

// vemos cuánto se aleja la rotación de ser ortogonal con la mayor suma absoluta por fila
// si la cota queda por debajo de 1, también cubre la distancia a su factor polar ortogonal
inline double rotation_defect(double const* rotation, std::size_t d, double margin) {
    std::vector<double> defects(d);
    for (std::size_t i = 0; i != d; ++i) {
        double const* row = rotation + i * d;
        double const squared = std::inner_product(row, row + d, row, 0.0);
        // con este filtro la norma real de la fila queda bajo sqrt(3) aun con redondeo
        if (!(squared <= 2.0))
            return (std::numeric_limits<double>::infinity)();
        defects[i] = std::abs(squared - 1.0);
    }
    for (std::size_t i = 0; i != d; ++i) {
        double const* row = rotation + i * d;
        for (std::size_t j = 0; j != i; ++j) {
            double const term = std::abs(std::inner_product(row, row + d, rotation + j * d, 0.0));
            defects[i] += term;
            defects[j] += term;
        }
    }
    // por cauchy-schwarz los productos absolutos de dos filas suman como máximo 3
    // dejamos margen para los redondeos del producto interno, la diagonal y las sumas
    double const entry_error = 16.0 * (double(d) + 2.0) * std::numeric_limits<double>::epsilon();
    double const bound = (*std::max_element(defects.begin(), defects.end()) + double(d) * entry_error) * (1 + margin);
    return std::nextafter(bound, (std::numeric_limits<double>::infinity)());
}

enum class exact_status_t { complete, pruned, nonfinite };

struct prefix_distance_t {
    exact_status_t status;
    float distance; // suma completa o parcial, según el estado
    std::size_t coordinates;
};

// si los primeros cuadrados ya pasan el límite, sumar más solo puede subir la distancia
inline prefix_distance_t l2sq_prefix(float const* a, float const* b, std::size_t d, float tau) noexcept {
    constexpr std::size_t block = 64;
    float sum = 0;
    std::size_t i = 0;
    for (; d - i > block; i += block) {
        sum = l2sq_accumulate(a + i, b + i, block, sum);
        if (sum > tau)
            return {std::isfinite(sum) ? exact_status_t::pruned : exact_status_t::nonfinite, sum, i + block};
    }
    sum = l2sq_accumulate(a + i, b + i, d - i, sum);
    return {std::isfinite(sum) ? exact_status_t::complete : exact_status_t::nonfinite, sum, d};
}

inline float assignment_l2sq(float const* point, float const* center, std::size_t dimensions, float best) noexcept {
    constexpr std::size_t block = 32;
    float sum = 0;
    std::size_t i = 0;
    for (; dimensions - i >= block; i += block) {
        for (std::size_t j = i; j != i + block; ++j) {
            float const delta = point[j] - center[j];
            sum += delta * delta;
        }
        // si empatan nos quedamos con el centro de menor id, que ya pasó
        if (sum >= best)
            return sum;
    }
    for (; i != dimensions; ++i) {
        float const delta = point[i] - center[i];
        sum += delta * delta;
    }
    return sum;
}

inline std::size_t nearest_centroid(float const* point, float const* centers, std::size_t dimensions,
                                    std::size_t nlist) noexcept {
    float best = l2sq(point, centers, dimensions);
    if (!std::isfinite(best))
        return nlist;
    std::size_t selected = 0;
    for (std::size_t j = 1; j != nlist; ++j) {
        float const candidate = assignment_l2sq(point, centers + j * dimensions, dimensions, best);
        if (!std::isfinite(candidate))
            return nlist;
        if (candidate < best) {
            best = candidate;
            selected = j;
        }
    }
    return selected;
}

inline std::uint64_t sample_offset(std::mt19937& rng, std::uint64_t remaining) noexcept {
    constexpr std::uint64_t range32 = std::uint64_t(std::mt19937::max()) + 1;
    std::uint64_t draw;
    if (remaining <= range32) {
        std::uint64_t const limit = range32 - range32 % remaining;
        do {
            draw = rng();
        } while (draw >= limit);
    } else {
        std::uint64_t const threshold = (std::uint64_t(0) - remaining) % remaining;
        do {
            draw = std::uint64_t(rng()) << 32;
            draw |= rng();
        } while (draw < threshold);
    }
    return draw % remaining;
}

// sacamos la misma muestra con fisher-yates que en ivf-flat para comparar la cuantización
inline bool train_centroids(float const* rows, std::size_t count, std::size_t stride, std::size_t dimensions,
                            std::size_t nlist, std::vector<float>& centers) {
    std::size_t const sample_size = (std::min)(count, std::size_t(32768));
    std::vector<std::size_t> ids(count);
    std::iota(ids.begin(), ids.end(), std::size_t(0));
    std::mt19937 rng(42);
    for (std::size_t i = 0; i != sample_size; ++i)
        std::swap(ids[i], ids[i + sample_offset(rng, count - i)]);

    for (std::size_t j = 0; j != nlist; ++j)
        std::copy_n(rows + ids[j] * stride, dimensions, centers.data() + j * dimensions);

    std::vector<double> sums(centers.size());
    std::vector<std::size_t> counts(nlist);
    for (std::size_t iteration = 0; iteration != 10; ++iteration) {
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);
        for (std::size_t i = 0; i != sample_size; ++i) {
            float const* point = rows + ids[i] * stride;
            std::size_t const j = nearest_centroid(point, centers.data(), dimensions, nlist);
            if (j == nlist)
                return false;
            double* sum = sums.data() + j * dimensions;
            for (std::size_t col = 0; col != dimensions; ++col)
                sum[col] += point[col];
            ++counts[j];
        }
        for (std::size_t j = 0; j != nlist; ++j)
            if (counts[j])
                for (std::size_t i = j * dimensions; i != (j + 1) * dimensions; ++i)
                    centers[i] = static_cast<float>(sums[i] / counts[j]);
    }
    return true;
}

inline std::size_t rotation_dimension(std::size_t d, ivf_rotation_t kind) noexcept {
    if (kind == ivf_rotation_t::qr_k)
        return d;
    if (kind != ivf_rotation_t::fwht_k || !d)
        return 0;
    std::size_t m = 1;
    while (m < d && m <= (std::numeric_limits<std::size_t>::max)() / 2)
        m *= 2;
    return m < d ? 0 : m;
}

inline unsigned char fwht_sign(std::mt19937& rng) noexcept { return static_cast<unsigned char>(rng() % 2); }

inline void generate_fwht_signs(std::size_t m, std::uint32_t seed, std::vector<unsigned char>& signs) {
    std::mt19937 rng(seed);
    signs.resize(3 * m);
    for (auto& sign : signs)
        sign = fwht_sign(rng);
}

// siguiendo la idea de gao y long, rotamos con fwht para repartir la varianza entre coordenadas
// rellenamos con ceros una vez y hacemos tres rondas de signos y mariposas normalizadas
inline void rotate_fwht(unsigned char const* signs, double const* input, std::size_t d, std::size_t m,
                        double unit, double* output) noexcept {
    std::copy_n(input, d, output);
    std::fill(output + d, output + m, 0.0);
    for (unsigned stage = 0; stage != 3; ++stage) {
        for (std::size_t i = 0; i != m; ++i)
            output[i] = signs[stage * m + i] ? output[i] : -output[i];
        for (std::size_t half = 1; half < m; half *= 2)
            for (std::size_t start = 0; start < m; start += 2 * half)
                for (std::size_t i = start; i != start + half; ++i) {
                    double const a = output[i], b = output[i + half];
                    output[i] = a + b;
                    output[i + half] = a - b;
                }
        for (std::size_t i = 0; i != m; ++i)
            output[i] *= unit;
    }
}

inline double residual(float const* row, float const* center, std::size_t d, double* output) noexcept {
    double norm_sq = 0;
    for (std::size_t i = 0; i != d; ++i) {
        double const delta = double(row[i]) - (center ? double(center[i]) : 0.0);
        output[i] = delta;
        norm_sq += delta * delta;
    }
    return norm_sq;
}

inline double norm_sq(float const* row, float const* center, std::size_t d) noexcept {
    double sum = 0;
    for (std::size_t i = 0; i != d; ++i) {
        double const delta = double(row[i]) - double(center[i]);
        sum += delta * delta;
    }
    return sum;
}

// redondeamos hacia arriba para que el vector quede dentro del radio de la lista
inline double conservative_radius(float const* row, float const* center, std::size_t d) noexcept {
    double const infinity = (std::numeric_limits<double>::infinity)();
    double sum = 0;
    for (std::size_t i = 0; i != d; ++i) {
        if (row[i] == center[i])
            continue;
        double const delta = std::nextafter(std::abs(double(row[i]) - double(center[i])), infinity);
        double const term = std::nextafter(delta * delta, infinity);
        sum = std::nextafter(sum + term, infinity);
    }
    return sum ? std::nextafter(std::sqrt(sum), infinity) : 0.0;
}

// bajamos la cota para que también valga con las restas, cuadrados y sumas en float32
// bernoulli nos da el factor 1 - (d + 3) * epsilon y restamos un denorm_min por cuadrado
// si el margen se come toda la cota, dejamos la lista activa
inline double lower_l2sq_f32(double center_l2_down, double radius_up, std::size_t d) noexcept {
    if (center_l2_down <= radius_up)
        return 0;
    double const lb = std::nextafter(center_l2_down - radius_up, 0.0);
    double const sq = std::nextafter(lb * lb, 0.0);
    double const factor = 1.0 - (double(d) + 3.0) * std::numeric_limits<float>::epsilon();
    double const slack = double(d) * std::numeric_limits<float>::denorm_min();
    if (factor <= 0)
        return 0;
    double const adjusted = std::nextafter(sq * factor, 0.0) - slack;
    return adjusted > 0 ? std::nextafter(adjusted, 0.0) : 0;
}

inline double up(double value) noexcept { return std::nextafter(value, (std::numeric_limits<double>::infinity)()); }

// hacemos el ajuste al revés para obtener un límite superior con el margen de float32
inline double inflate_l2sq_f32(double squared, std::size_t d) noexcept {
    double const factor = 1.0 - (double(d) + 3.0) * std::numeric_limits<float>::epsilon();
    double const slack = double(d) * std::numeric_limits<float>::denorm_min();
    return factor > 0 ? up(up(squared + slack) / factor) : (std::numeric_limits<double>::infinity)();
}

inline double norm_margin(std::size_t d) noexcept {
    return 32.0 * (double(d) + 8.0) * std::numeric_limits<double>::epsilon();
}

inline double fwht_dot_margin(std::size_t d, std::size_t m) noexcept {
    std::size_t levels = 0;
    for (std::size_t length = m; length > 1; length /= 2)
        ++levels;
    // cada capa de mariposas escala por sqrt(2) hasta que normalizamos la etapa
    // dejamos margen por el residuo, las tres etapas, la lut y las sumas del producto interno
    return norm_margin(d) + 32.0 * (double(m) + 3.0 * levels + 16.0) * std::numeric_limits<double>::epsilon();
}

inline bool finite_list_l2sq(double center_l2, double radius_up, std::size_t d, double margin) noexcept {
    double const reach = up(up(center_l2 * (1.0 + margin)) + radius_up);
    return inflate_l2sq_f32(up(reach * reach), d) <= (std::numeric_limits<float>::max)();
}

inline std::size_t words_for(std::size_t d) noexcept { return d / 64 + (d % 64 != 0); }

struct encoding_factors_t {
    double norm_x_c;
    double ip_xbar_obar;
    double norm_x_c_sq;
};

template <typename rotate_at>
inline encoding_factors_t encode_rotated(float const* row, float const* c, std::size_t d, std::size_t D,
                                         double unit, double* o, double* rotated, std::uint64_t* x_b,
                                         rotate_at&& rotate_input) noexcept {
    double const norm_x_c_sq = residual(row, c, d, o);
    double const norm_x_c = std::sqrt(norm_x_c_sq);
    std::fill_n(x_b, words_for(D), std::uint64_t(0));
    // si el residuo sale cero, dejamos el código en cero y evitamos dividir entre su norma
    if (norm_x_c == 0)
        return {0, 0, 0};
    for (std::size_t i = 0; i != d; ++i)
        o[i] /= norm_x_c;
    // para el vértice más cercano del cubo basta con guardar un bit por signo rotado
    rotate_input(o, rotated);
    double sum = 0;
    for (std::size_t i = 0; i != D; ++i) {
        if (rotated[i] >= 0)
            x_b[i / 64] |= std::uint64_t(1) << (i % 64);
        sum += std::abs(rotated[i]);
    }
    return {norm_x_c, sum * unit, norm_x_c_sq};
}

template <typename T> using byte_table_t = std::vector<std::array<T, 256>>;

inline std::size_t code_bytes(std::size_t D) noexcept { return D / 8 + (D % 8 != 0); }

// armamos la lut por byte para sumar ocho coordenadas de golpe
// guardamos las sumas para los 256 patrones de signos y el relleno aporta cero
template <typename T, typename coordinate_at>
inline void build_byte_table(byte_table_t<T>& table, std::size_t D, coordinate_at coordinate) {
    table.resize(code_bytes(D));
    for (std::size_t b = 0; b != table.size(); ++b) {
        double halves[2][16] = {};
        for (unsigned half = 0; half != 2; ++half) {
            unsigned patterns = 1;
            for (unsigned bit = 0; bit != 4; ++bit, patterns *= 2) {
                std::size_t const i = 8 * b + 4 * half + bit;
                double const value = i < D ? coordinate(i) : 0;
                for (unsigned p = 0; p != patterns; ++p) {
                    halves[half][p + patterns] = halves[half][p] + value;
                    halves[half][p] -= value;
                }
            }
        }
        for (unsigned high = 0; high != 16; ++high)
            for (unsigned low = 0; low != 16; ++low)
                table[b][16 * high + low] = static_cast<T>(halves[0][low] + halves[1][high]);
    }
}

template <typename T>
inline T byte_signed_dot(std::uint64_t const* x_b, byte_table_t<T> const& lut) noexcept {
    T sum = 0;
    std::size_t b = 0;
    for (; lut.size() - b >= 8; b += 8) {
        std::uint64_t const word = x_b[b / 8];
        for (unsigned byte = 0; byte != 8; ++byte)
            sum += lut[b + byte][static_cast<std::uint8_t>(word >> (8 * byte))];
    }
    for (; b != lut.size(); ++b)
        sum += lut[b][static_cast<std::uint8_t>(x_b[b / 8] >> (8 * (b % 8)))];
    return sum;
}

struct quantized_query_t {
    byte_table_t<std::int32_t> lut;
    std::vector<std::uint8_t> q_bar_u;
    double v_l = 0, delta = 0, residual_l2 = 0;

    void build(std::vector<double> const& rotated, double const* center, double norm_q_c, std::uint32_t seed) {
        std::size_t const D = rotated.size();
        auto q_prime = [&](std::size_t i) { return norm_q_c ? (rotated[i] - center[i]) / norm_q_c : 0.0; };
        v_l = q_prime(0);
        double v_r = v_l;
        for (std::size_t i = 1; i != D; ++i) {
            v_l = (std::min)(v_l, q_prime(i));
            v_r = (std::max)(v_r, q_prime(i));
        }
        delta = (v_r - v_l) / 255.0;
        q_bar_u.resize(D);
        // redondeamos al azar como en la ecuación 18, con semilla para repetir el resultado
        std::mt19937 rng(seed);
        double squared_error = 0;
        for (std::size_t i = 0; i != D; ++i) {
            double const value = q_prime(i);
            double const u = double(rng()) / 4294967296.0;
            int const level = delta ? (std::min)(255, (std::max)(0, int(std::floor((value - v_l) / delta + u)))) : 0;
            double const error = value - (v_l + delta * level);
            squared_error += error * error;
            q_bar_u[i] = static_cast<std::uint8_t>(level);
        }
        residual_l2 = std::sqrt(squared_error);
        build_byte_table(lut, D, [&](std::size_t i) { return q_bar_u[i]; });
    }
};

struct radial_factors_t {
    double norm_x_c;
    double norm_x_c_sq;
    double ip_xbar_obar; // cos(theta)
    double sine;
    double ip_xbar_c;
    std::int64_t sign_balance;
};

struct distance_interval_t {
    double est_dist, error_bound, projection;
};

// con la lut sacamos el producto interno aproximado y con las normas volvemos a distancia al cuadrado
template <typename projection_at>
inline distance_interval_t rabitq_estimate_distance_and_bound(radial_factors_t const& x, double norm_q_c,
                                                              double norm_q_c_sq, double epsilon_0, double query_error,
                                                              projection_at lut_projection) noexcept {
    double const radial_sum = x.norm_x_c_sq + norm_q_c_sq;
    if (!x.norm_x_c || !norm_q_c)
        return {radial_sum, 0, 0};
    double const projection = lut_projection();
    double const ip_xbar_qbar = projection / norm_q_c;
    double const cross = 2 * x.norm_x_c * norm_q_c;
    // dividimos por el coseno guardado para compensar lo que acortó la proyección
    double const est_dist = radial_sum - cross * (ip_xbar_qbar / x.ip_xbar_obar);
    // el seno mide lo que queda fuera de la proyección y sumamos el error si cuantizamos la consulta
    double const error_bound = cross * (epsilon_0 * x.sine + query_error) / x.ip_xbar_obar;
    return {est_dist, error_bound, projection};
}

struct cs_query_t {
    double norm_sq_down;
    double norm_sq_up;
    double projection_error;
};

// aca sacamos una cota segura de la distancia real con cauchy-schwarz
// el margen de las proyecciones cubre lo que se aleja la rotación de su factor polar
inline double lower_l2sq_cs(cs_query_t const& q, radial_factors_t const& row, double p, double cos_error,
                            double sin_error, double radial_margin) noexcept {
    constexpr double eps = 16.0 * std::numeric_limits<double>::epsilon();
    double const abs_p = std::abs(p);
    double const p_down = (std::max)(0.0, abs_p - q.projection_error) * (1.0 - eps);
    double const perp = std::sqrt((std::max)(0.0, q.norm_sq_up - p_down * p_down + eps * q.norm_sq_up));
    // para cubrir toda la parte perpendicular usamos la proyección más chica y la norma más grande
    double const u = row.ip_xbar_obar * p + (row.sine + sin_error) * perp + cos_error * abs_p + q.projection_error;
    double const r = row.norm_x_c * (u >= 0 ? 1.0 + radial_margin : 1.0 - radial_margin);
    double const lb = q.norm_sq_down + row.norm_x_c_sq * (1.0 - radial_margin) - 2.0 * r * u;
    // guardamos margen con los términos por separado, por si se cancelan al restar
    double const scale = q.norm_sq_up + row.norm_x_c_sq + row.norm_x_c * (abs_p + std::abs(u) + perp + q.projection_error);
    return lb - 4.0 * eps * scale;
}

template <typename entry_at>
inline void offer(std::vector<entry_at>& heap, std::size_t limit, entry_at const& candidate) {
    if (heap.size() < limit) {
        heap.push_back(candidate);
        std::push_heap(heap.begin(), heap.end());
    } else if (candidate < heap.front()) {
        std::pop_heap(heap.begin(), heap.end());
        heap.back() = candidate;
        std::push_heap(heap.begin(), heap.end());
    }
}

} // namespace ivf_rabitq_detail

enum class index_dense_backend_t { auto_k, ivf_rabitq_k, hnsw_k };

enum class ivf_progressive_mode_t { exact_k, budgeted_k, high_precision_k, adaptive_k };

// con presupuesto inicial en cero nos saltamos el calentamiento
struct ivf_progressive_search_config_t {
    ivf_progressive_mode_t mode = ivf_progressive_mode_t::exact_k;
    std::size_t init_nprobe = 1;
    std::size_t init_rerank_k = 100;
    // en budgeted_k también cuentan las verificaciones del calentamiento
    std::size_t max_exact_verifications = (std::numeric_limits<std::size_t>::max)();
    // adaptive_k y high_precision_k tienen tope de listas, y el segundo fija cuántos reordena
    std::size_t nprobe_max = 64;
    std::size_t rerank_k = 1000;
    // z es el parámetro del teorema 3.2, antes de ajustarlo por la dimensión del código
    double z = 3.0;
    bool quantize_query = false; // activa los 8 bits de la consulta en adaptive_k y high_precision_k
};

struct ivf_rabitq_search_stats_t {
    std::size_t centroids_compared = 0;
    std::size_t lists_probed = 0;
    std::size_t eligible_members = 0;
    std::size_t codes_evaluated = 0;
    std::size_t originals_verified = 0;
    std::size_t lists_pruned_by_bound = 0;
    std::size_t lists_exhausted = 0;
    std::size_t rabitq_codes_scored = 0;
    std::size_t exact_distances_computed = 0; // cuenta solo distancias a los originales
    bool terminated_by_bound = false;        // ya agotamos o podamos todas las listas de forma segura
    bool terminated_by_budget = false;       // cortamos con candidatos sin certificar
    // cada descarte va a un solo contador y puede contarse antes de pasar por el filtro
    std::size_t members_pruned_by_cluster = 0;
    std::size_t members_pruned_by_ring = 0;
    std::size_t members_pruned_by_cs = 0;
    std::size_t members_pruned_by_estimate = 0;
    std::size_t members_pruned_by_prefix = 0;
    std::size_t exact_distances_started = 0;
    std::size_t exact_coordinates_read = 0;
};

struct ivf_rabitq_list_view_t {
    float const* centroid;
    double radius_up; // radio sin elevar al cuadrado
    std::size_t size;
};

struct ivf_rabitq_memory_stats_t {
    std::size_t originals = 0;
    std::size_t rotation = 0;
    std::size_t centroids = 0;
    std::size_t lists = 0;
    std::size_t slots = 0;
    std::size_t key_lookup = 0;
    std::size_t unused_capacity = 0;
    std::size_t contexts = 0;

    std::size_t total() const noexcept {
        return originals + rotation + centroids + lists + slots + key_lookup + unused_capacity + contexts;
    }
};

template <typename key_at, typename slot_at, typename distance_at> struct ivf_rabitq_candidate_gt {
    key_at key;
    slot_at slot;
    distance_at distance;

    bool operator<(ivf_rabitq_candidate_gt const& other) const noexcept {
        if (distance != other.distance)
            return distance < other.distance;
        if (!(key == other.key))
            return ivf_rabitq_detail::key_order_gt<key_at>{}(key, other.key);
        return slot < other.slot;
    }
};

// dejamos códigos, radios y originales en el mismo orden para encontrar todo con la misma posición
template <typename key_at, typename slot_at> class index_ivf_rabitq_gt {
    template <typename, typename> friend class index_dense_gt;

  public:
    using result_entry_t = ivf_rabitq_candidate_gt<key_at, slot_at, float>;
    using estimate_entry_t = ivf_rabitq_candidate_gt<key_at, slot_at, double>;
    static constexpr std::size_t no_list() noexcept { return (std::numeric_limits<std::size_t>::max)(); }

  private:
    using radial_factors_t = ivf_rabitq_detail::radial_factors_t;
    struct scored_entry_t : estimate_entry_t {
        std::size_t list, position;
        scored_entry_t(key_at key, slot_at slot, double distance, std::size_t j, std::size_t p) noexcept
            : estimate_entry_t{key, slot, distance}, list(j), position(p) {}
    };

    struct slot_t {
        key_at detached_key; // clave de un slot libre o que falta enlazar al cargar v1
        std::size_t list;
        std::size_t position;
    };

    struct list_t {
        double radius_up = 0;
        bool sorted = true;
        std::vector<slot_at> slots;
        std::vector<key_at> keys;
        std::vector<radial_factors_t> factors;
        std::vector<std::uint64_t> codes;
        std::vector<float> originals;

        std::uint64_t const* code_at(std::size_t i, std::size_t words) const noexcept { return &codes[i * words]; }
        float const* original_at(std::size_t i, std::size_t d) const noexcept { return &originals[i * d]; }

        void reserve(std::size_t length, std::size_t words, std::size_t dimensions) {
            slots.reserve(length);
            keys.reserve(length);
            factors.reserve(length);
            codes.reserve(length * words);
            originals.reserve(length * dimensions);
        }

        void append(slot_at slot, key_at key, radial_factors_t const& row, std::uint64_t const* code, float const* original,
                    std::size_t words, std::size_t dimensions) {
            sorted = sorted && (factors.empty() || factors.back().norm_x_c <= row.norm_x_c);
            slots.push_back(slot);
            keys.push_back(key);
            factors.push_back(row);
            codes.insert(codes.end(), code, code + words);
            originals.insert(originals.end(), original, original + dimensions);
        }

        void clear() noexcept {
            radius_up = 0;
            sorted = true;
            slots.clear();
            keys.clear();
            factors.clear();
            codes.clear();
            originals.clear();
        }
    };

    struct center_rank_t {
        double distance;
        double norm_sq;
        std::size_t list;
        bool operator<(center_rank_t const& other) const noexcept {
            return distance < other.distance || (distance == other.distance && list < other.list);
        }
    };

    struct list_progress_t {
        double lower_sq = 0;
        std::size_t offset = no_list(); // dónde empieza la máscara de pendientes de esta lista
        std::size_t remaining = 0;
    };

    struct scoring_model_t {
        std::vector<double> rotated_centers;
        std::vector<double> center_norms_up;
        double defect = 0, cos_error = 0, sin_error = 0;
    };

    struct rotation_model_t {
        std::vector<double> qr;
        std::vector<unsigned char> signs;
    };

    struct context_t {
        std::vector<float> converted;
        std::vector<center_rank_t> order;
        std::vector<std::size_t> probes;
        std::vector<double> residual, rotated;
        ivf_rabitq_detail::byte_table_t<double> exact_lut;
        ivf_rabitq_detail::byte_table_t<float> float_lut;
        ivf_rabitq_detail::quantized_query_t quantized;
        bool use_integer = false;
        std::vector<scored_entry_t> estimates;
        std::vector<result_entry_t> results;
        std::vector<list_progress_t> progress;
        std::vector<unsigned char> pending; // guardamos pendientes de las listas del calentamiento
        std::vector<double> pending_projections;
        double query_norm_up = 0;
    };

    std::size_t const dimensions_, nlist_, code_dimensions_, words_;
    double const unit_, norm_margin_, dot_margin_;
    std::uint32_t const seed_;
    ivf_rotation_t const rotation_kind_;
    index_limits_t limits_{unreserved};
    std::vector<float> centroids_;
    rotation_model_t rotation_;
    scoring_model_t scoring_model_;
    std::vector<list_t> lists_;
    std::vector<slot_t> slots_;
    mutable std::vector<context_t> contexts_;
    std::vector<double> encode_residual_, encode_rotated_;
    std::vector<std::uint64_t> encode_code_;
    std::vector<float> insert_original_;
    bool layout_pending_ = false;

    index_ivf_rabitq_gt(std::size_t d, std::size_t nlist, std::size_t m, std::uint32_t seed,
                       ivf_rotation_t rotation_kind) noexcept
        : dimensions_(d), nlist_(nlist), code_dimensions_(m), words_(ivf_rabitq_detail::words_for(m)),
          unit_(1.0 / std::sqrt(double(m))), norm_margin_(ivf_rabitq_detail::norm_margin(d)),
          dot_margin_(rotation_kind == ivf_rotation_t::fwht_k ? ivf_rabitq_detail::fwht_dot_margin(d, m)
                                                             : norm_margin_ * (std::sqrt(double(d)) + 1)),
          seed_(seed), rotation_kind_(rotation_kind) {}

    bool trained() const noexcept { return !centroids_.empty(); }
    float const* centroid(std::size_t j) const noexcept { return centroids_.data() + j * dimensions_; }

    key_at& key_for(std::size_t slot) noexcept {
        auto& entry = slots_[slot];
        return entry.list == no_list() ? entry.detached_key : lists_[entry.list].keys[entry.position];
    }

    key_at const& key_for(std::size_t slot) const noexcept {
        auto const& entry = slots_[slot];
        return entry.list == no_list() ? entry.detached_key : lists_[entry.list].keys[entry.position];
    }

    float const* original_at(std::size_t slot) const noexcept {
        auto const& entry = slots_[slot];
        return entry.list == no_list() ? nullptr : lists_[entry.list].originals.data() + entry.position * dimensions_;
    }

    void rotate_coordinates(rotation_model_t const& model, double const* input, double* output) const noexcept {
        namespace detail = ivf_rabitq_detail;
        if (rotation_kind_ == ivf_rotation_t::fwht_k)
            detail::rotate_fwht(model.signs.data(), input, dimensions_, code_dimensions_, unit_, output);
        else
            detail::rotate(model.qr.data(), input, dimensions_, output);
    }

    char const* prepare_model(std::vector<float> const& centers, rotation_model_t const& rotation,
                              scoring_model_t& model) const {
        namespace detail = ivf_rabitq_detail;
        if (!detail::try_allocate([&] {
                model.defect = rotation_kind_ == ivf_rotation_t::fwht_k ? 0.0
                                                                      : detail::rotation_defect(rotation.qr.data(), dimensions_, norm_margin_);
                if (model.defect >= 0.5)
                    return;
                model.cos_error = detail::up(model.defect + dot_margin_);
                model.sin_error = detail::up(std::sqrt(2.0 * model.cos_error + 8 * std::numeric_limits<double>::epsilon()));
                model.rotated_centers.resize(nlist_ * code_dimensions_);
                model.center_norms_up.resize(nlist_);
                std::vector<double> input(dimensions_), rotated(code_dimensions_);
                for (std::size_t j = 0; j != nlist_; ++j) {
                    double const norm_sq = detail::residual(centers.data() + j * dimensions_, nullptr, dimensions_,
                                                            input.data());
                    model.center_norms_up[j] = std::sqrt(norm_sq) * (1.0 + norm_margin_);
                    rotate_coordinates(rotation, input.data(), rotated.data());
                    for (std::size_t i = 0; i != code_dimensions_; ++i)
                        model.rotated_centers[j * code_dimensions_ + i] = rotated[i];
                }
            }))
            return "Failed to allocate IVF rotation metadata";
        return model.defect < 0.5 ? nullptr : "IVF rotation is not sufficiently orthogonal";
    }

    radial_factors_t make_factors(ivf_rabitq_detail::encoding_factors_t const& f, std::uint64_t const* code,
                                  std::size_t j) const noexcept {
        if (f.norm_x_c == 0)
            return {0, 0, 0, 0, 0, 0};
        double const sine = std::sqrt((std::max)(0.0, 1.0 - f.ip_xbar_obar * f.ip_xbar_obar));
        auto const* center = scoring_model_.rotated_centers.data() + j * code_dimensions_;
        double center_dot = 0;
        std::int64_t sign_balance = 0;
        for (std::size_t i = 0; i != code_dimensions_; ++i) {
            int const sign = (code[i / 64] >> (i % 64)) & 1 ? 1 : -1;
            center_dot += sign * center[i];
            sign_balance += sign;
        }
        return {f.norm_x_c, f.norm_x_c_sq, f.ip_xbar_obar, sine, unit_ * center_dot, sign_balance};
    }

    // si no hay muestra usamos una sola lista con el centro en cero
    char const* train(float const* rows, std::size_t count, std::size_t stride) {
        if (rows) {
            if (count < nlist_ || nlist_ > 32768 || stride < dimensions_)
                return "Invalid IVF training shape";
            auto const elements = checked_mul_add(count - 1, stride, dimensions_);
            if (!elements || !checked_mul(elements.value, sizeof(float)))
                return "IVF training matrix is too large";
            for (std::size_t i = 0; i != count; ++i)
                if (!ivf_rabitq_detail::finite_row(rows + i * stride, dimensions_))
                    return "Non-finite IVF training vector";
        }

        std::vector<float> centers;
        rotation_model_t rotation;
        std::vector<list_t> lists;
        bool valid = false;
        if (!ivf_rabitq_detail::try_allocate([&] {
                centers.resize(nlist_ * dimensions_);
                lists.resize(nlist_);
                valid = !rows || ivf_rabitq_detail::train_centroids(rows, count, stride, dimensions_, nlist_, centers);
                if (!valid)
                    return;
                if (rotation_kind_ == ivf_rotation_t::fwht_k)
                    ivf_rabitq_detail::generate_fwht_signs(code_dimensions_, seed_, rotation.signs);
                else {
                    rotation.qr.resize(dimensions_ * dimensions_);
                    valid = ivf_rabitq_detail::generate_rotation(dimensions_, seed_, rotation.qr);
                }
            }))
            return "Failed to allocate the IVF model";
        if (!valid)
            return "Non-finite IVF training distance or rotation";
        scoring_model_t model;
        if (char const* error = prepare_model(centers, rotation, model))
            return error;
        centroids_.swap(centers);
        rotation_ = std::move(rotation);
        scoring_model_ = std::move(model);
        lists_.swap(lists);
        layout_pending_ = false;
        return nullptr;
    }

    char const* prepare_insert(float const* original, std::size_t& j, double& radius, radial_factors_t& factors) {
        j = ivf_rabitq_detail::nearest_centroid(original, centroids_.data(), dimensions_, nlist_);
        if (j == nlist_)
            return "Non-finite IVF assignment distance";
        list_t& list = lists_[j];
        std::size_t const length = list.slots.size() + 1;
        if (!checked_mul(length, words_) || !checked_mul(length, dimensions_))
            return "IVF list storage is too large";
        if (!ivf_rabitq_detail::try_allocate([&] {
                insert_original_.assign(original, original + dimensions_);
                if (length > list.slots.capacity() || length > list.keys.capacity() || length > list.factors.capacity() ||
                    length * words_ > list.codes.capacity() || length * dimensions_ > list.originals.capacity()) {
                    auto const doubled = checked_mul((std::max)(std::size_t(4), length - 1), 2);
                    std::size_t const capacity = doubled && checked_mul(doubled.value, words_) &&
                                                         checked_mul(doubled.value, dimensions_) ? doubled.value : length;
                    list.reserve(capacity, words_, dimensions_);
                }
                encode_residual_.resize(dimensions_);
                encode_rotated_.resize(code_dimensions_);
                encode_code_.resize(words_);
            }))
            return "Failed to allocate IVF list storage";
        original = insert_original_.data();
        float const* center = centroid(j);
        auto const encoding = ivf_rabitq_detail::encode_rotated(
            original, center, dimensions_, code_dimensions_, unit_, encode_residual_.data(), encode_rotated_.data(),
            encode_code_.data(), [&](double const* input, double* output) { rotate_coordinates(rotation_, input, output); });
        factors = make_factors(encoding, encode_code_.data(), j);
        radius = ivf_rabitq_detail::conservative_radius(original, center, dimensions_);
        if (!std::isfinite(radius) || !std::isfinite(factors.norm_x_c) ||
            (factors.norm_x_c && (!std::isfinite(factors.ip_xbar_obar) || factors.ip_xbar_obar <= 0)))
            return "Non-finite or invalid RaBitQ encoding";
        return nullptr;
    }

    void insert(slot_at slot, key_at key, std::size_t j, double radius, radial_factors_t const& factors) {
        list_t& list = lists_[j];
        slot_t const entry{key_at{}, j, list.slots.size()};
        if (std::size_t(slot) == slots_.size())
            slots_.push_back(entry);
        else
            slots_[std::size_t(slot)] = entry;
        list.append(slot, key, factors, encode_code_.data(), insert_original_.data(), words_, dimensions_);
        layout_pending_ |= !list.sorted;
        list.radius_up = (std::max)(list.radius_up, radius);
    }

    void remove(slot_at slot, key_at free_key) noexcept {
        slot_t& entry = slots_[std::size_t(slot)];
        list_t& list = lists_[entry.list];
        std::size_t const position = entry.position;
        std::size_t const last = list.slots.size() - 1;
        if (position != last) {
            slot_at const moved = list.slots[last];
            list.slots[position] = moved;
            slots_[std::size_t(moved)].position = position;
            list.keys[position] = list.keys[last];
            list.factors[position] = list.factors[last];
            std::copy_n(list.codes.data() + last * words_, words_, list.codes.data() + position * words_);
            std::copy_n(list.originals.data() + last * dimensions_, dimensions_,
                        list.originals.data() + position * dimensions_);
            if (position + 1 < last && list.factors[position].norm_x_c > list.factors[position + 1].norm_x_c) {
                list.sorted = false;
                layout_pending_ = true;
            }
        }
        list.slots.pop_back();
        list.keys.pop_back();
        list.factors.pop_back();
        list.codes.resize(last * words_);
        list.originals.resize(last * dimensions_);
        if (!last)
            list.clear();
        entry = {free_key, no_list(), 0};
    }

    bool finalize(bool compact) {
        namespace detail = ivf_rabitq_detail;
        std::vector<std::size_t> order;
        bool const succeeded = detail::try_allocate([&] {
            for (auto& list : lists_) {
                std::size_t const size = list.slots.size();
                if (!list.sorted || (compact && size && list.originals.size() != list.originals.capacity())) {
                    order.resize(size);
                    std::iota(order.begin(), order.end(), std::size_t(0));
                    if (!list.sorted)
                        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                            double const ra = list.factors[a].norm_x_c, rb = list.factors[b].norm_x_c;
                            return ra != rb ? ra < rb : a < b;
                        });
                    list_t packed;
                    packed.radius_up = list.radius_up;
                    packed.reserve(compact ? size : list.slots.capacity(), words_, dimensions_);
                    for (std::size_t p : order)
                        packed.append(list.slots[p], list.keys[p], list.factors[p], list.code_at(p, words_),
                                      list.original_at(p, dimensions_), words_, dimensions_);
                    list = std::move(packed);
                    for (std::size_t i = 0; i != size; ++i)
                        slots_[std::size_t(list.slots[i])].position = i;
                }
            }
        });
        layout_pending_ = !succeeded;
        return !layout_pending_;
    }

    void clear() noexcept {
        slots_.clear();
        for (auto& list : lists_)
            list.clear();
        layout_pending_ = false;
    }

    void prepare_scoring(float const* query, context_t& ctx, bool high_precision = false, bool integer = false) const {
        namespace detail = ivf_rabitq_detail;
        ctx.residual.resize(dimensions_);
        ctx.rotated.resize(code_dimensions_);
        double const sq = detail::residual(query, nullptr, dimensions_, ctx.residual.data());
        ctx.query_norm_up = std::sqrt(sq) * (1.0 + norm_margin_);
        rotate_coordinates(rotation_, ctx.residual.data(), ctx.rotated.data());
        // usamos la lut entera si la suma de hasta 255 por coordenada cabe en int32
        ctx.use_integer = integer && code_dimensions_ <= std::size_t(INT32_MAX / 255);
        ctx.float_lut.clear();
        if (ctx.use_integer)
            return;
        auto coordinate = [&](std::size_t i) { return ctx.rotated[i]; };
        double const summands = double(detail::code_bytes(code_dimensions_));
        if (high_precision && summands * std::numeric_limits<float>::epsilon() < 0.25 &&
            ctx.query_norm_up * std::sqrt(double(code_dimensions_)) < 0.5 * (std::numeric_limits<float>::max)())
            detail::build_byte_table(ctx.float_lut, code_dimensions_, coordinate);
        else
            detail::build_byte_table(ctx.exact_lut, code_dimensions_, coordinate);
    }

    void prepare_cluster_lut(center_rank_t const& rank, context_t& ctx) const {
        if (ctx.use_integer)
            ctx.quantized.build(ctx.rotated, &scoring_model_.rotated_centers[rank.list * code_dimensions_],
                                rank.distance, seed_ + static_cast<std::uint32_t>(rank.list));
    }

    // aca sale la proyección del residuo rotado, el estimador la divide por la norma
    double projection(list_t const& list, std::size_t i, double norm_q_c, context_t const& ctx) const noexcept {
        namespace detail = ivf_rabitq_detail;
        auto const& x = list.factors[i];
        if (!norm_q_c || !x.norm_x_c)
            return 0;
        auto const* x_b = list.code_at(i, words_);
        if (ctx.use_integer) {
            auto const& q = ctx.quantized;
            auto const sum = detail::byte_signed_dot(x_b, q.lut);
            return norm_q_c * unit_ * (q.delta * sum + q.v_l * x.sign_balance);
        }
        double const dot = ctx.float_lut.empty() ? detail::byte_signed_dot(x_b, ctx.exact_lut)
                                                 : detail::byte_signed_dot(x_b, ctx.float_lut);
        return unit_ * dot - x.ip_xbar_c;
    }

    template <typename predicate_at, typename observe_at>
    char const* score_list(std::size_t j, double norm_sq, std::size_t limit, predicate_at& allow, context_t& ctx,
                           ivf_rabitq_search_stats_t& stats, std::size_t& visited, observe_at&& observe) const {
        auto const& list = lists_[j];
        double const norm_q_c = std::sqrt(norm_sq);
        prepare_cluster_lut({norm_q_c, norm_sq, j}, ctx);
        for (std::size_t i = 0; i != list.slots.size(); ++i) {
            ++visited;
            auto const& key = list.keys[i];
            if (!allow(key))
                continue;
            ++stats.eligible_members;
            ++stats.codes_evaluated;
            auto const score = ivf_rabitq_detail::rabitq_estimate_distance_and_bound(
                list.factors[i], norm_q_c, norm_sq, 0, 0, [&] { return projection(list, i, norm_q_c, ctx); });
            if (!std::isfinite(score.est_dist))
                return "Non-finite RaBitQ score";
            observe(i, key, score.projection);
            ivf_rabitq_detail::offer(ctx.estimates, limit, scored_entry_t{key, list.slots[i], score.est_dist, j, i});
        }
        return nullptr;
    }

    static void order_reranking(context_t& ctx) {
        std::sort(ctx.estimates.begin(), ctx.estimates.end(), [](scored_entry_t const& a, scored_entry_t const& b) {
            return a.list != b.list ? a.list < b.list : a.position < b.position;
        });
    }

    float exact_distance(float const* query, list_t const& list, std::size_t position,
                         ivf_rabitq_search_stats_t& stats) const noexcept {
        ++stats.exact_distances_started;
        ++stats.originals_verified;
        stats.exact_coordinates_read += dimensions_;
        return ivf_rabitq_detail::l2sq(query, list.original_at(position, dimensions_), dimensions_);
    }

    char const* search_flat(float const* query, std::size_t limit, std::size_t nprobe, context_t& ctx,
                            ivf_rabitq_search_stats_t& stats) const {
        namespace detail = ivf_rabitq_detail;
        if (!detail::finite_row(query, dimensions_))
            return "Non-finite IVF-Flat query vector";
        ctx.order.clear();
        ctx.probes.clear();
        ctx.results.clear();
        if (!detail::try_allocate([&] {
                ctx.order.reserve(nlist_);
                ctx.probes.reserve(nprobe);
                ctx.results.reserve(limit);
            }))
            return "Failed to allocate IVF-Flat search buffers";

        // primero ordenamos los centroides más cercanos a la consulta y saltamos las listas vacías
        for (std::size_t j = 0; j != nlist_; ++j) {
            double const sq = detail::norm_sq(query, centroid(j), dimensions_);
            if (!lists_[j].slots.empty())
                ctx.order.push_back({std::sqrt(sq), sq, j});
        }
        nprobe = (std::min)(nprobe, ctx.order.size());
        std::partial_sort(ctx.order.begin(), ctx.order.begin() + nprobe, ctx.order.end());
        for (std::size_t p = 0; p != nprobe; ++p) {
            std::size_t const j = ctx.order[p].list;
            ctx.probes.push_back(j);
            auto const& list = lists_[j];
            for (std::size_t i = 0; i != list.slots.size(); ++i) {
                float const distance = exact_distance(query, list, i, stats);
                if (!std::isfinite(distance))
                    return "Non-finite IVF-Flat distance";
                detail::offer(ctx.results, limit, result_entry_t{list.keys[i], list.slots[i], distance});
            }
        }
        std::sort_heap(ctx.results.begin(), ctx.results.end());
        stats.centroids_compared = nlist_;
        stats.lists_probed = stats.lists_exhausted = nprobe;
        stats.eligible_members = stats.exact_distances_computed = stats.originals_verified;
        return nullptr;
    }

    template <typename predicate_at>
    char const* search(float const* query, std::size_t wanted, std::size_t nprobe, std::size_t rerank_k, bool exact,
                        predicate_at& allow, std::size_t live, context_t& ctx,
                        ivf_rabitq_search_stats_t& stats, std::size_t& visited) const {
        if (!ivf_rabitq_detail::finite_row(query, dimensions_))
            return "Non-finite IVF query vector";
        std::size_t const exact_limit = (std::min)(wanted, live);
        std::size_t const estimate_limit = (std::min)((std::max)(wanted, rerank_k), live);
        ctx.results.clear();
        ctx.probes.clear();
        ctx.estimates.clear();
        if (!ivf_rabitq_detail::try_allocate([&] {
                ctx.results.reserve(exact_limit);
                if (!exact) {
                    ctx.order.resize(nlist_);
                    ctx.probes.reserve(nprobe);
                    prepare_scoring(query, ctx);
                }
            }))
            return "Failed to allocate IVF search buffers";

        auto verify = [&](list_t const& list, std::size_t i) {
            float const distance = exact_distance(query, list, i, stats);
            if (!std::isfinite(distance))
                return false;
            ivf_rabitq_detail::offer(ctx.results, exact_limit, result_entry_t{list.keys[i], list.slots[i], distance});
            return true;
        };
        if (exact) {
            for (auto const& list : lists_)
                for (std::size_t i = 0; i != list.slots.size(); ++i) {
                    ++visited;
                    if (allow(list.keys[i])) {
                        ++stats.eligible_members;
                        if (!verify(list, i))
                            return "Non-finite exact IVF distance";
                    }
                }
        } else {
            for (std::size_t j = 0; j != nlist_; ++j) {
                float const distance = ivf_rabitq_detail::l2sq(query, centroid(j), dimensions_);
                if (!std::isfinite(distance))
                    return "Non-finite distance to an IVF centroid";
                ctx.order[j] = {distance, 0, j};
            }
            stats.centroids_compared = nlist_;
            std::partial_sort(ctx.order.begin(), ctx.order.begin() + nprobe, ctx.order.end());
            stats.lists_probed = nprobe;
            std::size_t covered = 0;
            for (std::size_t i = 0; i != nprobe; ++i) {
                std::size_t const j = ctx.order[i].list;
                ctx.probes.push_back(j);
                covered += lists_[j].slots.size();
            }
            if (!ivf_rabitq_detail::try_allocate([&] { ctx.estimates.reserve((std::min)(covered, estimate_limit)); }))
                return "Failed to allocate the RaBitQ candidate heap";
            for (std::size_t j : ctx.probes)
                if (char const* error = score_list(j, ivf_rabitq_detail::norm_sq(query, centroid(j), dimensions_),
                                                          estimate_limit, allow, ctx, stats, visited,
                                                          [](std::size_t, key_at const&, double) {}))
                    return error;
            order_reranking(ctx);
            for (auto const& entry : ctx.estimates)
                if (!verify(lists_[entry.list], entry.position))
                    return "Non-finite reranking distance";
        }
        std::sort_heap(ctx.results.begin(), ctx.results.end());
        return nullptr;
    }

    using heap_keys_t = std::set<key_at, ivf_rabitq_detail::key_order_gt<key_at>>;

    // si la inserción no asegura claves únicas, el heap se queda con el mejor vecino de cada clave
    // en empate gana el slot más chico, aunque no haya tabla de búsqueda por clave
    static void offer_distinct(std::vector<result_entry_t>& heap, std::size_t limit, result_entry_t candidate,
                               heap_keys_t* keys) {
        if (heap.size() == limit && !(candidate < heap.front()))
            return;
        if (keys) {
            if (!keys->insert(candidate.key).second) {
                auto retained = std::find_if(heap.begin(), heap.end(), [&](result_entry_t const& e) {
                    return e.key == candidate.key;
                });
                if (candidate < *retained) {
                    *retained = candidate;
                    std::make_heap(heap.begin(), heap.end());
                }
                return;
            }
            if (heap.size() == limit)
                keys->erase(heap.front().key);
        }
        ivf_rabitq_detail::offer(heap, limit, candidate);
    }

    static void exhaust(list_progress_t& progress, ivf_rabitq_search_stats_t& stats) noexcept {
        progress.remaining = 0;
        ++stats.lists_exhausted;
    }

    static void prune_cluster(list_progress_t& progress, ivf_rabitq_search_stats_t& stats) noexcept {
        stats.members_pruned_by_cluster += progress.remaining;
        progress.remaining = 0;
        ++stats.lists_pruned_by_bound;
    }

    void prepare_lists(float const* query, context_t& ctx, ivf_rabitq_search_stats_t& stats) const {
        ctx.order.clear();
        ctx.order.reserve(nlist_);
        ctx.progress.assign(nlist_, list_progress_t{});
        for (std::size_t j = 0; j != nlist_; ++j) {
            double const sq = ivf_rabitq_detail::norm_sq(query, centroid(j), dimensions_);
            auto const& list = lists_[j];
            if (list.slots.empty())
                continue;
            double const distance = std::sqrt(sq);
            ctx.order.push_back({distance, sq, j});
            ctx.progress[j].lower_sq =
                ivf_rabitq_detail::lower_l2sq_f32(distance * (1.0 - norm_margin_), list.radius_up, dimensions_);
            ctx.progress[j].remaining = list.slots.size();
        }
        stats.centroids_compared = nlist_;
        std::sort(ctx.order.begin(), ctx.order.end());
    }

    template <typename predicate_at, typename verify_at>
    char const* warm_up(std::size_t probes, std::size_t limit, bool cache_projections, predicate_at& allow,
                        verify_at& verify, context_t& ctx, ivf_rabitq_search_stats_t& stats, std::size_t& visited) const {
        if (!limit || !probes)
            return nullptr;
        probes = (std::min)(probes, ctx.order.size());
        std::size_t covered = 0;
        for (std::size_t i = 0; i != probes; ++i) {
            std::size_t const j = ctx.order[i].list;
            ctx.probes.push_back(j);
            ctx.progress[j].offset = covered;
            covered += lists_[j].slots.size();
        }
        ctx.pending.assign(covered, 0);
        if (cache_projections)
            ctx.pending_projections.resize(covered);
        ctx.estimates.reserve((std::min)(covered, limit));
        for (std::size_t i = 0; i != probes; ++i) {
            auto const& rank = ctx.order[i];
            auto& progress = ctx.progress[rank.list];
            std::size_t const before = stats.eligible_members;
            auto mark_pending = [&](std::size_t p, key_at const&, double projection) {
                ctx.pending[progress.offset + p] = 1;
                if (cache_projections)
                    ctx.pending_projections[progress.offset + p] = projection;
            };
            if (char const* error = score_list(rank.list, rank.norm_sq, limit, allow, ctx, stats, visited,
                                                       mark_pending))
                return error;
            progress.remaining = stats.eligible_members - before;
            if (!progress.remaining)
                exhaust(progress, stats);
        }
        order_reranking(ctx);
        for (auto const& entry : ctx.estimates) {
            if (!verify(lists_[entry.list], entry.position))
                return "Non-finite exact IVF distance";
            auto& progress = ctx.progress[entry.list];
            ctx.pending[progress.offset + entry.position] = 0;
            if (!--progress.remaining)
                exhaust(progress, stats);
        }
        return nullptr;
    }

    std::pair<std::size_t, std::size_t> ring(list_t const& list, double distance, double cutoff_sq) const noexcept {
        double const reach = ivf_rabitq_detail::up(std::sqrt(cutoff_sq));
        double const from = (distance * (1.0 - norm_margin_) - reach) * (1.0 - norm_margin_);
        double const through = (distance * (1.0 + norm_margin_) + reach) * (1.0 + norm_margin_);
        auto const first = std::lower_bound(list.factors.begin(), list.factors.end(), from,
                                            [](radial_factors_t const& row, double r) { return row.norm_x_c < r; });
        auto const last = std::upper_bound(first, list.factors.end(), through,
                                           [](double r, radial_factors_t const& row) { return r < row.norm_x_c; });
        return {std::size_t(first - list.factors.begin()), std::size_t(last - list.factors.begin())};
    }

    ivf_rabitq_detail::cs_query_t prepare_cs(center_rank_t const& rank, context_t const& ctx) const noexcept {
        // si la consulta y el centro casi se cancelan al restar, usamos ambas normas para el margen
        double const projection_error = rank.norm_sq ? ivf_rabitq_detail::up(
            (scoring_model_.defect * rank.distance * (1.0 + norm_margin_) +
             dot_margin_ * (ctx.query_norm_up + scoring_model_.center_norms_up[rank.list])) * (1.0 + norm_margin_)) : 0;
        return {rank.norm_sq * (1.0 - norm_margin_), rank.norm_sq * (1.0 + norm_margin_), projection_error};
    }

    template <typename predicate_at, typename verify_at>
    char const* search_high_precision(std::size_t wanted, std::size_t limit, std::size_t probes, bool unique_keys,
                                      predicate_at& allow, verify_at& verify, context_t& ctx,
                                      ivf_rabitq_search_stats_t& stats, std::size_t& visited) const {
        namespace detail = ivf_rabitq_detail;
        heap_keys_t witness_keys;
        std::size_t witnesses = 0;
        double tau_up = 0;
        for (auto const& rank : ctx.order) {
            auto& progress = ctx.progress[rank.list];
            if (witnesses == wanted && progress.lower_sq > tau_up) {
                prune_cluster(progress, stats);
                continue;
            }
            if (ctx.probes.size() == probes)
                break;
            ctx.probes.push_back(rank.list);
            std::size_t const before = stats.eligible_members;
            // antes de reordenar, usamos k candidatos válidos para fijar un tope con el triángulo
            // ese tope sirve para saltar listas y las verificaciones comparten el mismo presupuesto
            auto witness = [&](std::size_t i, key_at const& key, double) {
                if (witnesses == wanted || (!unique_keys && !witness_keys.insert(key).second))
                    return;
                ++witnesses;
                double const r = lists_[rank.list].factors[i].norm_x_c;
                double const distance_up = detail::up((rank.distance + r) * (1.0 + norm_margin_));
                double const upper = detail::inflate_l2sq_f32(detail::up(distance_up * distance_up), dimensions_);
                tau_up = (std::max)(tau_up, upper <= (std::numeric_limits<float>::max)()
                                                ? upper : (std::numeric_limits<double>::infinity)());
            };
            if (char const* error = score_list(rank.list, rank.norm_sq, limit, allow, ctx, stats, visited, witness))
                return error;
            progress.remaining = stats.eligible_members - before;
            if (!progress.remaining)
                exhaust(progress, stats);
        }
        order_reranking(ctx);
        for (auto const& entry : ctx.estimates) {
            if (!verify(lists_[entry.list], entry.position))
                return "Non-finite reranking distance";
            auto& progress = ctx.progress[entry.list];
            if (!--progress.remaining)
                exhaust(progress, stats);
        }
        for (auto& progress : ctx.progress) {
            if (!progress.remaining)
                continue;
            if (ctx.results.size() == wanted && progress.lower_sq > double(ctx.results.front().distance))
                prune_cluster(progress, stats);
            else
                stats.terminated_by_budget = true;
        }
        return nullptr;
    }

    template <typename predicate_at>
    char const* search_progressive(float const* query, std::size_t wanted, ivf_progressive_search_config_t const& config,
                                   bool unique_keys, predicate_at& allow, std::size_t live,
                                   context_t& ctx, ivf_rabitq_search_stats_t& stats, std::size_t& visited) const {
        namespace detail = ivf_rabitq_detail;
        if (!ivf_rabitq_detail::finite_row(query, dimensions_))
            return "Non-finite IVF query vector";
        // el adaptativo limita las listas y puede podar con la cota del paper
        // en exacto, si el estimador sugiere podar, igual se pide una cota segura
        bool const exact = config.mode == ivf_progressive_mode_t::exact_k;
        bool const high_precision = config.mode == ivf_progressive_mode_t::high_precision_k;
        bool const adaptive = config.mode == ivf_progressive_mode_t::adaptive_k;
        if (adaptive && (!config.nprobe_max || !std::isfinite(config.z) || config.z < 0))
            return "Adaptive IVF needs a positive probe count and a finite nonnegative z";
        if (high_precision && (!config.nprobe_max || !config.rerank_k))
            return "High precision IVF needs positive probe and reranking budgets";
        std::size_t const budget = (exact || adaptive) ? no_list() : high_precision ? config.rerank_k : config.max_exact_verifications;
        std::size_t const capacity = (std::min)((std::min)(wanted, live), budget);
        ctx.results.clear();
        ctx.probes.clear();
        ctx.estimates.clear();
        ctx.results.reserve(capacity);
        ctx.probes.reserve(nlist_);
        prepare_lists(query, ctx, stats);
        heap_keys_t keys;
        auto retain = [&](list_t const& list, std::size_t i, float distance) {
            offer_distinct(ctx.results, capacity, {list.keys[i], list.slots[i], distance}, unique_keys ? nullptr : &keys);
        };
        auto verify = [&](list_t const& list, std::size_t i) {
            float const distance = exact_distance(query, list, i, stats);
            if (!std::isfinite(distance))
                return false;
            retain(list, i, distance);
            return true;
        };
        std::size_t const warm_limit = (std::min)(config.init_rerank_k, budget);
        ctx.use_integer = false;
        if (exact || adaptive || high_precision || (warm_limit && config.init_nprobe))
            prepare_scoring(query, ctx, high_precision || adaptive, (high_precision || adaptive) && config.quantize_query);
        if (high_precision) {
            std::size_t const limit = (std::min)(live, budget);
            ctx.estimates.reserve(limit);
            if (char const* error = search_high_precision(wanted, limit, config.nprobe_max, unique_keys,
                                                         allow, verify, ctx, stats, visited))
                return error;
        } else {
            if (!adaptive)
                if (char const* error = warm_up(config.init_nprobe, warm_limit, exact, allow, verify, ctx, stats, visited))
                    return error;
            auto verify_pending = [&](list_t const& list, std::size_t i, bool bound_prefix, double tau) {
                if (!bound_prefix || !std::isfinite(tau))
                    return verify(list, i);
                auto const evaluated = detail::l2sq_prefix(query, list.original_at(i, dimensions_), dimensions_,
                                                           static_cast<float>(tau));
                ++stats.exact_distances_started;
                stats.exact_coordinates_read += evaluated.coordinates;
                if (evaluated.status == detail::exact_status_t::pruned) {
                    ++stats.members_pruned_by_prefix;
                    return true;
                }
                if (evaluated.status == detail::exact_status_t::nonfinite)
                    return false;
                ++stats.originals_verified;
                retain(list, i, evaluated.distance);
                return true;
            };
            if (char const* error = scan_pending(config, wanted, budget, allow, verify_pending, ctx, stats, visited))
                return error;
        }
        stats.lists_probed = ctx.probes.size();
        stats.terminated_by_bound = !stats.terminated_by_budget;
        std::sort_heap(ctx.results.begin(), ctx.results.end());
        return nullptr;
    }

    struct cutoff_t {
        double worst_topk_dist = (std::numeric_limits<double>::infinity)();
        double real_l2sq = (std::numeric_limits<double>::infinity)();

        void tighten(context_t const& ctx, std::size_t wanted, std::size_t d) noexcept {
            if (ctx.results.size() == wanted && ctx.results.front().distance < worst_topk_dist) {
                worst_topk_dist = ctx.results.front().distance;
                real_l2sq = ivf_rabitq_detail::inflate_l2sq_f32(worst_topk_dist, d);
            }
        }
    };

    std::pair<std::size_t, std::size_t> cluster_ring(list_t const& list, list_progress_t& progress, double norm_q_c,
                                                     double cutoff, ivf_rabitq_search_stats_t& stats,
                                                     context_t const& ctx) const noexcept {
        auto const bounds = ring(list, norm_q_c, cutoff);
        auto const first = bounds.first, last = bounds.second;
        std::size_t discarded = first + list.slots.size() - last;
        if (progress.offset != no_list()) {
            auto pending = ctx.pending.begin() + progress.offset;
            discarded = std::count(pending, pending + first, 1) + std::count(pending + last, pending + list.slots.size(), 1);
        }
        stats.members_pruned_by_ring += discarded;
        progress.remaining -= discarded;
        return bounds;
    }

    template <typename predicate_at>
    bool eligible(list_t const& list, std::size_t i, list_progress_t& progress, context_t const& ctx,
                  predicate_at& allow, ivf_rabitq_search_stats_t& stats, std::size_t& visited) const {
        if (progress.offset != no_list())
            return ctx.pending[progress.offset + i] != 0;
        ++visited;
        if (!allow(list.keys[i])) {
            --progress.remaining;
            return false;
        }
        ++stats.eligible_members;
        return true;
    }

    ivf_rabitq_detail::distance_interval_t cluster_estimate(center_rank_t const& rank, std::size_t i,
                                                            double epsilon_0, context_t const& ctx,
                                                            ivf_rabitq_search_stats_t& stats) const noexcept {
        auto const& list = lists_[rank.list];
        auto const offset = ctx.progress[rank.list].offset;
        return ivf_rabitq_detail::rabitq_estimate_distance_and_bound(
            list.factors[i], rank.distance, rank.norm_sq, epsilon_0, ctx.use_integer ? ctx.quantized.residual_l2 : 0,
            [&] {
                if (offset != no_list())
                    return ctx.pending_projections[offset + i];
                ++stats.codes_evaluated;
                return projection(list, i, rank.distance, ctx);
            });
    }

    template <typename predicate_at, typename verify_at>
    char const* search_ivf_cluster(center_rank_t const& rank, ivf_progressive_search_config_t const& config,
                                   double epsilon_0, std::size_t wanted, std::size_t budget, cutoff_t& cutoff,
                                   predicate_at& allow, verify_at& verify, context_t& ctx,
                                   ivf_rabitq_search_stats_t& stats, std::size_t& visited) const {
        auto& progress = ctx.progress[rank.list];
        if (!progress.remaining)
            return nullptr;
        auto const& list = lists_[rank.list];
        bool const exact = config.mode == ivf_progressive_mode_t::exact_k;
        bool const adaptive = config.mode == ivf_progressive_mode_t::adaptive_k;
        bool const finite = ivf_rabitq_detail::finite_list_l2sq(rank.distance, list.radius_up, dimensions_, norm_margin_);
        // si ni el punto más cercano de la esfera alcanza el top k, saltamos toda la lista
        if ((!exact || finite) && progress.lower_sq > cutoff.worst_topk_dist) {
            prune_cluster(progress, stats);
            return nullptr;
        }
        if (adaptive && ctx.probes.size() == config.nprobe_max)
            stats.terminated_by_budget = true;
        if (stats.terminated_by_budget)
            return nullptr;
        if (progress.offset == no_list())
            ctx.probes.push_back(rank.list);
        bool const geometric = finite && (exact || adaptive);
        std::pair<std::size_t, std::size_t> rows(0, list.slots.size());
        // como las filas van por radio, nos quedamos con el anillo que todavía puede entrar al top k
        if (geometric && std::isfinite(cutoff.real_l2sq))
            rows = cluster_ring(list, progress, rank.distance, cutoff.real_l2sq, stats, ctx);
        prepare_cluster_lut(rank, ctx);
        auto const cs = prepare_cs(rank, ctx);
        for (std::size_t i = rows.first; i != rows.second; ++i) {
            if (!eligible(list, i, progress, ctx, allow, stats, visited))
                continue;
            if (stats.originals_verified == budget) {
                stats.terminated_by_budget = true;
                break;
            }
            --progress.remaining;
            if (geometric && std::isfinite(cutoff.real_l2sq)) {
                auto const r = cluster_estimate(rank, i, epsilon_0, ctx, stats);
                double const threshold = exact ? cutoff.real_l2sq : cutoff.worst_topk_dist;
                if (r.est_dist - r.error_bound > threshold) {
                    // en exacto confirmamos con cauchy-schwarz para cubrir hasta el redondeo
                    auto const& model = scoring_model_;
                    if (!exact || ivf_rabitq_detail::lower_l2sq_cs(cs, list.factors[i], r.projection, model.cos_error,
                                                                   model.sin_error, norm_margin_) > cutoff.real_l2sq) {
                        ++(exact ? stats.members_pruned_by_cs : stats.members_pruned_by_estimate);
                        continue;
                    }
                }
            }
            // si toca verificar, igual podemos parar cuando la suma parcial pasa al peor vecino
            if (!verify(list, i, geometric && dimensions_ > 64, cutoff.worst_topk_dist))
                return "Non-finite exact IVF distance";
            cutoff.tighten(ctx, wanted, dimensions_);
        }
        if (!progress.remaining)
            exhaust(progress, stats);
        return nullptr;
    }

    template <typename predicate_at, typename verify_at>
    char const* scan_pending(ivf_progressive_search_config_t const& config, std::size_t wanted, std::size_t budget,
                             predicate_at& allow, verify_at& verify, context_t& ctx,
                             ivf_rabitq_search_stats_t& stats, std::size_t& visited) const {
        if (config.mode == ivf_progressive_mode_t::budgeted_k)
            std::sort(ctx.order.begin(), ctx.order.end(), [&](center_rank_t const& a, center_rank_t const& b) {
                double const x = ctx.progress[a.list].lower_sq, y = ctx.progress[b.list].lower_sq;
                return x != y ? x < y : a < b;
            });
        std::size_t const D = code_dimensions_;
        // en el teorema 3.2, el margen del producto interno usa z / sqrt(d - 1) con la dimensión rotada
        // en adaptativo pasamos ese margen a distancia al cuadrado y se lo restamos al estimado para podar
        double const epsilon_0 = config.mode == ivf_progressive_mode_t::adaptive_k && D > 1
                                   ? (std::min)(1.0, config.z / std::sqrt(double(D - 1))) : 1.0;
        cutoff_t cutoff;
        cutoff.tighten(ctx, wanted, dimensions_);
        for (auto const& rank : ctx.order)
            if (char const* error = search_ivf_cluster(rank, config, epsilon_0, wanted, budget, cutoff,
                                                      allow, verify, ctx, stats, visited))
                return error;
        stats.terminated_by_budget |= stats.members_pruned_by_estimate != 0;
        return nullptr;
    }
};

} // namespace usearch
} // namespace unum

// aca armamos la cabecera little-endian del índice para poder cargarlo sin volver a entrenar
// qr usa el formato v1 y fwht usa v2 con los datos extra de la rotación
namespace unum {
namespace usearch {
namespace ivf_rabitq_detail {

inline char const* file_magic(ivf_rotation_t rotation) noexcept {
    return rotation == ivf_rotation_t::fwht_k ? "UIVFRBQ2" : "UIVFRBQ1";
}
inline bool has_file_magic(void const* bytes) noexcept {
    return std::memcmp(bytes, file_magic(ivf_rotation_t::qr_k), 8) == 0 ||
           std::memcmp(bytes, file_magic(ivf_rotation_t::fwht_k), 8) == 0;
}

inline void put_le(unsigned char* bytes, std::uint64_t value, std::size_t width) noexcept {
    for (std::size_t i = 0; i != width; ++i)
        bytes[i] = static_cast<unsigned char>(value >> (8 * i));
}

inline std::uint64_t get_le(unsigned char const* bytes, std::size_t width) noexcept {
    std::uint64_t value = 0;
    for (std::size_t i = 0; i != width; ++i)
        value |= std::uint64_t(bytes[i]) << (8 * i);
    return value;
}

inline bool little_endian() noexcept {
    std::uint16_t const one = 1;
    return *reinterpret_cast<unsigned char const*>(&one) == 1;
}

template <typename scalar_at> bool direct_scalar_bytes() noexcept {
    return little_endian() || sizeof(scalar_at) == 1 || std::is_same<scalar_at, uuid_t>::value ||
           std::is_same<scalar_at, uint40_t>::value;
}

template <typename output_at, typename scalar_at>
bool write_scalars(output_at& output, scalar_at const* values, std::size_t count) {
    if (!count)
        return true;
    std::size_t const width = sizeof(scalar_at);
    if (direct_scalar_bytes<scalar_at>())
        return output(values, count * width);
    auto const* src = reinterpret_cast<unsigned char const*>(values);
    unsigned char bytes[4096];
    for (std::size_t start = 0; start != count;) {
        std::size_t const length = (std::min)(count - start, sizeof(bytes) / width);
        for (std::size_t i = 0; i != length; ++i)
            std::reverse_copy(src + (start + i) * width, src + (start + i + 1) * width, bytes + i * width);
        if (!output(bytes, length * width))
            return false;
        start += length;
    }
    return true;
}

template <typename input_at, typename scalar_at>
bool read_scalars(input_at& input, scalar_at* values, std::size_t count) {
    if (!count)
        return true;
    std::size_t const width = sizeof(scalar_at);
    if (!input(values, count * width))
        return false;
    if (!direct_scalar_bytes<scalar_at>()) {
        auto* bytes = reinterpret_cast<unsigned char*>(values);
        for (std::size_t i = 0; i != count; ++i)
            std::reverse(bytes + i * width, bytes + (i + 1) * width);
    }
    return true;
}

template <typename scalar_at, bool is_enum = std::is_enum<scalar_at>::value> struct file_scalar_gt {
    static scalar_kind_t kind() noexcept { return scalar_kind<scalar_at>(); }
};

template <typename scalar_at> struct file_scalar_gt<scalar_at, true> {
    static scalar_kind_t kind() noexcept { return scalar_kind<typename std::underlying_type<scalar_at>::type>(); }
};

inline std::size_t file_key_width(scalar_kind_t kind) noexcept {
    switch (kind) {
    case scalar_kind_t::i8_k: case scalar_kind_t::u8_k: return 1;
    case scalar_kind_t::i16_k: case scalar_kind_t::u16_k: return 2;
    case scalar_kind_t::i32_k: case scalar_kind_t::u32_k: return 4;
    case scalar_kind_t::u40_k: return 5;
    case scalar_kind_t::i64_k: case scalar_kind_t::u64_k: return 8;
    case scalar_kind_t::uuid_k: return 16;
    default: return 0;
    }
}

inline std::size_t file_slot_width(scalar_kind_t kind) noexcept {
    switch (kind) {
    case scalar_kind_t::u8_k: case scalar_kind_t::u16_k: case scalar_kind_t::u32_k:
    case scalar_kind_t::u40_k: case scalar_kind_t::u64_k: return file_key_width(kind);
    default: return 0;
    }
}

struct file_header_t {
    static constexpr std::size_t fixed_prefix_bytes() noexcept { return 66; }
    static constexpr std::size_t fwht_descriptor_bytes() noexcept { return 16; }
    static constexpr std::size_t section_count() noexcept { return 3; }

    scalar_kind_t key_kind = scalar_kind_t::unknown_k;
    scalar_kind_t slot_kind = scalar_kind_t::unknown_k;
    std::size_t d = 0, m = 0, words = 0, nlist = 0, nprobe = 0, rerank_k = 0;
    std::uint32_t seed = 0;
    ivf_rotation_t rotation = ivf_rotation_t::qr_k;
    bool trained = false, multi = false;
    unsigned char free_key[16] = {};
    std::size_t physical = 0, live = 0;
    // tamaños en bytes del modelo, los slots con sus originales y las listas invertidas
    std::size_t sections[3] = {};

    std::size_t header_bytes() const noexcept {
        return fixed_prefix_bytes() + (rotation == ivf_rotation_t::fwht_k ? fwht_descriptor_bytes() : 0) +
               file_key_width(key_kind) + 5 * 8;
    }

    bool layout(std::size_t* sizes) const noexcept {
        std::size_t const key_width = file_key_width(key_kind);
        std::size_t const slot_width = file_slot_width(slot_kind);
        if (!key_width || !slot_width || !d || !m || m != rotation_dimension(d, rotation) || words != words_for(m) ||
            !nlist || !nprobe || nprobe > nlist || !rerank_k || live > physical)
            return false;
        if (!trained) {
            std::fill_n(sizes, section_count(), std::size_t(0));
            return !physical;
        }
        auto const centers = checked_mul(d, nlist);
        auto const square_d = checked_mul(d, d);
        auto const rotation_bytes = rotation == ivf_rotation_t::fwht_k ? checked_mul(m, 3)
                                    : square_d ? checked_mul(square_d.value, 8) : square_d;
        auto const center_bytes = centers ? checked_mul(centers.value, 4) : centers;
        auto const radii_bytes = checked_mul(nlist, 8);
        if (!rotation_bytes || !center_bytes || !radii_bytes)
            return false;
        auto const center_and_radii = checked_add(center_bytes.value, radii_bytes.value);
        auto const model_bytes =
            center_and_radii ? checked_add(rotation_bytes.value, center_and_radii.value) : center_and_radii;

        auto const vector_bytes = checked_mul(d, 4);
        auto const keys_bytes = checked_mul(physical, key_width);
        auto const live_bytes = vector_bytes ? checked_mul(live, vector_bytes.value) : vector_bytes;
        if (!model_bytes || !keys_bytes || !live_bytes)
            return false;
        auto const keys_and_live = checked_add(keys_bytes.value, live_bytes.value);
        auto const slots_bytes =
            keys_and_live ? checked_mul_add(physical - live, slot_width, keys_and_live.value) : keys_and_live;
        auto const row_bytes = checked_mul_add(words, 8, slot_width + 16);
        auto const offsets_bytes = checked_mul_add(nlist, 8, 8);
        if (!slots_bytes || !row_bytes || !offsets_bytes)
            return false;
        auto const lists_bytes = checked_mul_add(live, row_bytes.value, offsets_bytes.value);
        if (!lists_bytes)
            return false;

        sizes[0] = model_bytes.value;
        sizes[1] = slots_bytes.value;
        sizes[2] = lists_bytes.value;
        return true;
    }

    std::size_t bytes() const noexcept {
        auto total = checked_add(header_bytes(), sections[0]);
        for (std::size_t i = 1; total && i != section_count(); ++i)
            total = checked_add(total.value, sections[i]);
        return total ? total.value : 0;
    }

    template <typename output_at> bool write(output_at& output) const {
        unsigned char prefix[fixed_prefix_bytes()] = {};
        bool const fwht = rotation == ivf_rotation_t::fwht_k;
        std::memcpy(prefix, file_magic(rotation), 8);
        put_le(prefix + 8, fwht ? 2 : 1, 4);
        prefix[12] = static_cast<unsigned char>(metric_kind_t::l2sq_k);
        prefix[13] = static_cast<unsigned char>(scalar_kind_t::f32_k);
        prefix[14] = static_cast<unsigned char>(key_kind);
        prefix[15] = static_cast<unsigned char>(slot_kind);
        put_le(prefix + 16, d, 8);
        put_le(prefix + 24, words, 8);
        put_le(prefix + 32, nlist, 8);
        put_le(prefix + 40, nprobe, 8);
        put_le(prefix + 48, rerank_k, 8);
        put_le(prefix + 56, seed, 4);
        put_le(prefix + 60, 1, 4); // versión del generador de la rotación
        prefix[64] = trained;
        prefix[65] = multi;
        if (!output(prefix, sizeof(prefix)))
            return false;
        if (fwht) {
            unsigned char descriptor[fwht_descriptor_bytes()];
            put_le(descriptor, m, 8);
            put_le(descriptor + 8, 2, 4);  // tres rondas de signos y hadamard
            put_le(descriptor + 12, 1, 4); // hadamard de sylvester con 1/sqrt(m) por ronda
            if (!output(descriptor, sizeof(descriptor)))
                return false;
        }
        std::uint64_t const tail[] = {physical, live, sections[0], sections[1], sections[2]};
        return output(free_key, file_key_width(key_kind)) && write_scalars(output, tail, 5);
    }

    // la firma de ocho bytes ya se leyó para elegir el formato
    template <typename input_at> char const* read_after_magic(input_at& input, void const* magic) {
        unsigned char prefix[fixed_prefix_bytes()];
        if (!input(prefix + 8, sizeof(prefix) - 8))
            return "Truncated IVF metadata";
        bool const fwht = std::memcmp(magic, file_magic(ivf_rotation_t::fwht_k), 8) == 0;
        if (get_le(prefix + 8, 4) != (fwht ? 2u : 1u) || get_le(prefix + 60, 4) != 1 ||
            prefix[12] != static_cast<unsigned char>(metric_kind_t::l2sq_k) ||
            prefix[13] != static_cast<unsigned char>(scalar_kind_t::f32_k) || prefix[64] > 1 || prefix[65] > 1)
            return "Unsupported IVF format, rotation generator or metric";
        key_kind = static_cast<scalar_kind_t>(prefix[14]);
        slot_kind = static_cast<scalar_kind_t>(prefix[15]);
        std::size_t const key_width = file_key_width(key_kind);
        if (!key_width || !file_slot_width(slot_kind))
            return "Unsupported IVF key or slot type";
        std::size_t* dimensions[] = {&d, &words, &nlist, &nprobe, &rerank_k};
        for (std::size_t i = 0; i != 5; ++i) {
            auto const value = checked_size_from_u64(get_le(prefix + 16 + i * 8, 8));
            if (!value)
                return "Unrepresentable IVF dimensions or search parameters";
            *dimensions[i] = value.value;
        }
        seed = static_cast<std::uint32_t>(get_le(prefix + 56, 4));
        trained = prefix[64];
        multi = prefix[65];
        rotation = fwht ? ivf_rotation_t::fwht_k : ivf_rotation_t::qr_k;
        m = d;
        if (fwht) {
            unsigned char descriptor[fwht_descriptor_bytes()];
            if (!input(descriptor, sizeof(descriptor)))
                return "Truncated IVF rotation descriptor";
            auto const width = checked_size_from_u64(get_le(descriptor, 8));
            if (!width || get_le(descriptor + 8, 4) != 2 || get_le(descriptor + 12, 4) != 1)
                return "Unsupported IVF rotation descriptor";
            m = width.value;
        }
        std::uint64_t tail[5];
        if (!input(free_key, key_width) || !read_scalars(input, tail, 5))
            return "Truncated IVF section descriptors";
        std::size_t* counts[] = {&physical, &live, sections, sections + 1, sections + 2};
        for (std::size_t i = 0; i != 5; ++i) {
            auto const value = checked_size_from_u64(tail[i]);
            if (!value)
                return "Unrepresentable IVF slot count or section size";
            *counts[i] = value.value;
        }
        std::size_t expected[section_count()];
        if (!layout(expected) || !bytes() || !std::equal(expected, expected + section_count(), sections))
            return "Invalid IVF dimensions or section sizes";
        return nullptr;
    }
};

} // namespace ivf_rabitq_detail
} // namespace usearch
} // namespace unum
