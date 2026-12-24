#pragma once
// The mouse between two of Morrowind's reads (mgedinput.cpp). Counts since launch: `seen` = all that has come in, `given` = what
// Morrowind has had. Looking takes nothing from Morrowind: what is read here is handed over with its next read. Any thread.
// False = no mouse (not acquired, no device).
namespace MouseTap {
    bool look(long long seen[2], long long given[2]);
}
