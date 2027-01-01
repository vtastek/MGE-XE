#pragma once

// Which places have distant land: the outside world and the interiors the distant land program put objects in.
namespace DlPlaces {
    // interior = the cell's name, "" for the outside world. The list is read from disk at the first question.
    bool has(const char* interior);
}
