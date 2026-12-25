#pragma once

#include <string>
#include <utility>
#include <vector>

// Text kept inside the picture (PNG tEXt chunks, Latin-1): keyword (1-79 characters), value.
using PngText = std::vector<std::pair<std::string, std::string>>;

// pngSaveBGRA - Non-compressing PNG encoder. Accepts BGRA data but does not save alpha.
bool pngSaveBGRA(const char* path, const void* data, unsigned int width, unsigned int height, unsigned int stride, const PngText& text = {});
