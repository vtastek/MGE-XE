#pragma once
// A std::thread that DETACHES if it is still joinable when destroyed, instead of std::terminate.
//
// Every static/global thread in mgecore needs this. At process exit Windows kills the other threads first, then runs
// mgecore's static destructors (DLL_PROCESS_DETACH). A plain std::thread whose owner never ran its normal stop/join
// is still "joinable" there, and ~thread() calls std::terminate -> abort (crash dump 2026-12-16 09:37: abort inside
// mgecore's _execute_onexit_table). Joining instead would wait under the loader lock on a thread that no longer runs.
// Normal teardown still joins; this only covers the exits that skip it.
#include <thread>

struct DetachingThread : std::thread {
    DetachingThread() = default;
    DetachingThread(DetachingThread&&) = default;
    using std::thread::operator=;
    ~DetachingThread() { if (joinable()) { detach(); } }
};
