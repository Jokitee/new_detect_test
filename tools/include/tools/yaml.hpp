#ifndef TOOLS__YAML_HPP
#define TOOLS__YAML_HPP

#include <yaml-cpp/yaml.h>
#include <cstdlib>

#include "tools/log.hpp"

namespace tools {

inline YAML::Node load(const std::string& path) {
    try {
        return YAML::LoadFile(path);
    } catch (const YAML::BadFile& e) {
        RM_ERR_DETAIL("YamlLoader", "Failed to load YAML file", e.what());
        std::exit(1);
    } catch (const YAML::ParserException& e) {
        RM_ERR_DETAIL("YamlLoader", "YAML syntax parse error", e.what());
        std::exit(1);
    }
}

template <typename T>
inline T read(const YAML::Node& yaml, const std::string& key) {
    if (yaml[key]) return yaml[key].as<T>();
    RM_ERR_DETAIL("YamlLoader", "Required YAML key not found", key);
    std::exit(1);
}

}  // namespace tools

#endif  // TOOLS__YAML_HPP
