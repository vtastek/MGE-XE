#pragma once
// The frame limiter's second half (mged3d8device.cpp): called right before a world picture goes to the window, waits for
// the frame's deadline there. No-op without an FPS limit.
void framePacePicture();
// A keep-alive picture just went to the window (any thread): the next picture's deadline is one period after it.
void framePaceNoteKeepAlive();
// Milliseconds the limiter has held the main thread since the last call (main thread).
double framePaceTakeWaited();
