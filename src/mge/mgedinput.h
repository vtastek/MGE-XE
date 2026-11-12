#pragma once

#include "proxydx/directin8.h"



// The keyboard state MW last read through the proxy (DIK code; true = down). MW holds the keyboard through
// DirectInput, so this sees keys that GetAsyncKeyState may not (the dev panel's typing, renderprocess.cpp).
bool MGEDInputKeyDown(unsigned dik);

class MGEProxyDirectInput : public ProxyDirectInput {
public:
    enum KeyBehavior { TAP, PUSH, HAMMER, AHAMMER, DISALLOW };
    static bool mouseClick;
    static int modifierKeys;

    static void changeKeyBehavior(DWORD key, KeyBehavior kb, bool on);

public:
    MGEProxyDirectInput(IDirectInput8* real) : ProxyDirectInput(real) {}

    IDirectInputDevice8* factoryProxyInput(IDirectInputDevice8* device, REFGUID g);
};
