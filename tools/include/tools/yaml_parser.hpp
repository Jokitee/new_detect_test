/*
================================================================================
 文件名：yaml_parser.hpp
 功 能：轻量扁平 YAML 键值与数组解析工具
================================================================================
*/

#pragma once

#include "tools/log.hpp"

#include <array>
#include <ostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace tools {
namespace cfg {

using YamlMap = std::unordered_map<std::string, std::string>;

bool parse_flat_yaml(const std::string& path, YamlMap& kv_out);
int parse_flag01(const YamlMap& kv, const std::string& key, int def_val);
int parse_int(const YamlMap& kv, const std::string& key, int def_val);
double parse_double(const YamlMap& kv, const std::string& key, double def_val);
std::string parse_string(const YamlMap& kv, const std::string& key, const std::string& def_val);

template <size_t N>
void parse_double_array(const YamlMap& kv, const std::string& key, std::array<double, N>& out) {
    auto it = kv.find(key);
    if (it == kv.end()) return;
    std::string raw = it->second;
    for (char& c : raw) {
        if (c == '[' || c == ']' || c == ',') c = ' ';
    }
    std::istringstream iss(raw);
    std::vector<double> vals;
    double x = 0.0;
    while (iss >> x) vals.push_back(x);
    if (vals.size() != N) {
        RM_WARN_DETAIL("ConfigLoader", "Array length mismatch in config",
                          key + " expected=" + std::to_string(N) + " got=" + std::to_string(vals.size()));
        return;
    }
    for (size_t i = 0; i < N; ++i) out[i] = vals[i];
}

template <size_t N>
void write_yaml_array(std::ostream& os, const std::string& key, const std::array<double, N>& arr) {
    os << key << ": [";
    for (size_t i = 0; i < N; ++i) {
        if (i > 0) os << ", ";
        os << arr[i];
    }
    os << "]\n";
}

}  // namespace cfg
}  // namespace tools
