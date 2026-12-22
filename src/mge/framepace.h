#pragma once
// The frame limiter's second half (mged3d8device.cpp): called right before a world picture goes to the window, waits for
// the frame's deadline there. No-op without an FPS limit.
void framePacePicture();
