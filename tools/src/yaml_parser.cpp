#include "tools/yaml_parser.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>

namespace tools {
namespace cfg {
namespace {

std::string trim(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

std::string strip_comment(const std::string& line) {
    bool in_quote = false;
    char qchar = '\0';
    for (size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (in_quote) {
            if (c == qchar) in_quote = false;
        } else if (c == '"' || c == '\'') {
            in_quote = true;
            qchar = c;
        } else if (c == '#') {
            return line.substr(0, i);
        }
    }
    return line;
}

std::string unquote(std::string s) {
    s = trim(s);
    if (s.size() >= 2 &&
        ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
        return s.substr(1, s.size() - 2);
    }
    return s;
}

}  // namespace

bool parse_flat_yaml(const std::string& path, YamlMap& kv_out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;

    std::string line, pending_key, pending_val;
    bool in_array = false;
    while (std::getline(ifs, line)) {
        const std::string clean = trim(strip_comment(line));
        if (clean.empty()) continue;

        if (in_array) {
            pending_val += " " + clean;
            if (clean.find(']') != std::string::npos) {
                kv_out[pending_key] = trim(pending_val);
                in_array = false;
                pending_key.clear();
                pending_val.clear();
            }
            continue;
        }

        const size_t colon = clean.find(':');
        if (colon == std::string::npos) continue;
        const std::string key = trim(clean.substr(0, colon));
        const std::string val = trim(clean.substr(colon + 1));
        if (key.empty()) continue;

        if (!val.empty() && val.front() == '[' && val.find(']') == std::string::npos) {
            pending_key = key;
            pending_val = val;
            in_array = true;
        } else {
            kv_out[key] = val;
        }
    }
    if (in_array && !pending_key.empty()) {
        kv_out[pending_key] = trim(pending_val);
    }
    return true;
}

int parse_flag01(const YamlMap& kv, const std::string& key, int def_val) {
    auto it = kv.find(key);
    if (it == kv.end()) return def_val;
    std::string v = unquote(it->second);
    std::string low = v;
    std::transform(low.begin(), low.end(), low.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (low == "true" || low == "on" || low == "yes" || low == "1") return 1;
    if (low == "false" || low == "off" || low == "no" || low == "0") return 0;
    try {
        return std::stoi(v) != 0 ? 1 : 0;
    } catch (...) {
        RM_WARN_DETAIL("ConfigLoader", "Invalid boolean/flag value in config", key + "=" + v);
        return def_val;
    }
}

int parse_int(const YamlMap& kv, const std::string& key, int def_val) {
    auto it = kv.find(key);
    if (it == kv.end()) return def_val;
    try {
        return std::stoi(unquote(it->second));
    } catch (...) {
        RM_WARN_DETAIL("ConfigLoader", "Invalid integer value in config", key + "=" + it->second);
        return def_val;
    }
}

double parse_double(const YamlMap& kv, const std::string& key, double def_val) {
    auto it = kv.find(key);
    if (it == kv.end()) return def_val;
    try {
        return std::stod(unquote(it->second));
    } catch (...) {
        RM_WARN_DETAIL("ConfigLoader", "Invalid floating-point value in config", key + "=" + it->second);
        return def_val;
    }
}

std::string parse_string(const YamlMap& kv, const std::string& key, const std::string& def_val) {
    auto it = kv.find(key);
    return (it == kv.end()) ? def_val : unquote(it->second);
}

}  // namespace cfg
}  // namespace tools

