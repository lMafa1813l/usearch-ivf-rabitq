#pragma once

#include <usearch/index_ivf_rabitq.hpp>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace annbin {
namespace bin = unum::usearch::ivf_rabitq_detail;

template <typename scalar_t> class matrix_t {
    std::string path_;
    std::ifstream file_;
    std::size_t rows_ = 0, cols_ = 0;

  public:
    matrix_t(std::string const& path, unsigned type, bool optional = false) : path_(path) {
        errno = 0;
        file_.open(path, std::ios::binary | std::ios::ate);
        if (!file_) {
            if (optional && errno == ENOENT)
                return;
            throw std::runtime_error("No se pudo abrir " + path_);
        }
        auto const length = file_.tellg();
        file_.seekg(0);
        unsigned char header[32];
        if (!file_.read(reinterpret_cast<char*>(header), sizeof(header)) ||
            std::memcmp(header, "ANNBIN\0", 8) != 0 || bin::get_le(header + 8, 4) != 1 ||
            bin::get_le(header + 12, 4) != type)
            throw std::runtime_error("Encabezado ANNBIN incorrecto: " + path_);

        auto const rows = bin::get_le(header + 16, 8), cols = bin::get_le(header + 24, 8);
        auto const max_cells = (std::numeric_limits<std::size_t>::max)() / sizeof(scalar_t);
        if (!rows || !cols || rows > max_cells / cols || length < std::streamoff(sizeof(header)) ||
            std::uint64_t(length - std::streamoff(sizeof(header))) != rows * cols * sizeof(scalar_t))
            throw std::runtime_error("Tamano ANNBIN incorrecto: " + path_);
        rows_ = std::size_t(rows);
        cols_ = std::size_t(cols);
    }

    std::size_t rows() const { return rows_; }
    std::size_t cols() const { return cols_; }

    std::vector<scalar_t> read(std::size_t first, std::size_t count) {
        if (first > rows_ || count > rows_ - first)
            throw std::runtime_error("Fila fuera de rango en " + path_);
        file_.seekg(32 + std::streamoff(first * cols_ * sizeof(scalar_t)));
        std::vector<scalar_t> values(count * cols_);
        auto read_bytes = [&](void* dst, std::size_t size) {
            return !!file_.read(static_cast<char*>(dst), size);
        };
        for (std::size_t offset = 0; offset < values.size();) {
            auto const chunk = (std::min)(values.size() - offset, std::size_t(1) << 22);
            if (!bin::read_scalars(read_bytes, values.data() + offset, chunk))
                throw std::runtime_error("Lectura incompleta: " + path_);
            offset += chunk;
        }
        return values;
    }
};
} // namespace annbin
