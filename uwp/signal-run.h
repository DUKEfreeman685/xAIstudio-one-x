#pragma once
#include <string>
namespace xllama {
struct SignalRun {
    // Each move consumes one unit. Recharge stations work only once.
    int pos = 0, power = 10, mask = 0;
    bool won() const { return pos == 24 && (mask & 3) == 3; }
    bool ended() const { return won() || power == 0; }
    char cell(int i) const {
        switch (i) {
        case 6: case 8: case 16: case 17: case 18: return '#';
        case 4: return mask & 1 ? '.' : 'R';
        case 20: return mask & 2 ? '.' : 'R';
        case 12: return mask & 4 ? '.' : '+';
        case 24: return 'H';
        default: return '.';
        }
    }
    void move(int dx, int dy) {
        if (ended()) return;
        int x=pos%5+dx, y=pos/5+dy;
        if (x<0 || x>=5 || y<0 || y>=5 || cell(y*5+x)=='#') return;
        pos=y*5+x;
        --power;
        if (pos==4) mask|=1;
        if (pos==20) mask|=2;
        if (cell(pos)=='+') { power+=8; mask|=4; }
    }
    std::wstring report() const {
        std::wstring map;
        for(int i=0;i<25;++i) {
            map += i==pos ? L'@' : static_cast<wchar_t>(cell(i));
            if (i%5==4) map+=L'\n';
        }
        return L"Signal Run. Suggest my next move in one short sentence. I am @. Collect every remaining R, then reach H at bottom right. Move one square up/down/left/right per energy. # is blocked, + grants 8 energy once. Energy: "+std::to_wstring(power)+L". Map from top to bottom:\n"+map;
    }
};
}
