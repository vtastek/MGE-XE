#include "ipc/bridge.h"
#include "support/log.h"

IPC::MapViewOfFile3_t IPC::MapViewOfFile3 = nullptr;
IPC::UnmapViewOfFile2_t IPC::UnmapViewOfFile2 = nullptr;
IPC::UnmapViewOfFileEx_t IPC::UnmapViewOfFileEx = nullptr;
IPC::VirtualAlloc2_t IPC::VirtualAlloc2 = nullptr;

bool IPC::initImports() {
    auto kernel32 = LoadLibraryA("Kernel32.dll");
    if (kernel32 == NULL) {
        return false;
    }

    auto kernelbase = LoadLibraryA("Kernelbase.dll");
    if (kernelbase == NULL) {
        FreeLibrary(kernel32);
        return false;
    }

    // the docs claim MapViewOfFile3 and VirtualAlloc2 are in kernel32, but they're actually in kernelbase
    IPC::MapViewOfFile3 = reinterpret_cast<IPC::MapViewOfFile3_t>(GetProcAddress(kernelbase, "MapViewOfFile3"));
    IPC::UnmapViewOfFile2 = reinterpret_cast<IPC::UnmapViewOfFile2_t>(GetProcAddress(kernelbase, "UnmapViewOfFile2"));
    IPC::UnmapViewOfFileEx = reinterpret_cast<IPC::UnmapViewOfFileEx_t>(GetProcAddress(kernel32, "UnmapViewOfFileEx"));
    IPC::VirtualAlloc2 = reinterpret_cast<IPC::VirtualAlloc2_t>(GetProcAddress(kernelbase, "VirtualAlloc2"));

    auto success = IPC::MapViewOfFile3 != nullptr && IPC::UnmapViewOfFile2 != nullptr && IPC::UnmapViewOfFileEx != nullptr && IPC::VirtualAlloc2 != nullptr;
    if (!success) {
        FreeLibrary(kernel32);
        FreeLibrary(kernelbase);
        IPC::MapViewOfFile3 = nullptr;
        IPC::UnmapViewOfFile2 = nullptr;
        IPC::UnmapViewOfFileEx = nullptr;
        IPC::VirtualAlloc2 = nullptr;
    }

    return success;
}
