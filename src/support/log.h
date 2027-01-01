#pragma once

#include <cstddef>

// The log file of this process.
namespace LOG {
    bool open(const char* filename);
    std::size_t write(const char* str);
    std::size_t logline(const char* fmt, ...);
    // A message and, after it, what Windows says went wrong (GetLastError). Never capped.
    std::size_t winerror(const char* fmt, ...);
    void flush();
    // true when this install asked for the full log (verbose_log.txt beside the exe). Gate
    // developer-only dumps and self-tests on it; everything else is budgeted per tag regardless.
    bool verbose();
    void close();
    // Wall-clock milliseconds since this PROCESS was created (GetProcessTimes): the [startup]
    // timeline's clock, so its marks line up across DLL load, init, menu and first world frame.
    double sinceLaunchMs();
}
