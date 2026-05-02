#include<bits/stdc++.h>
 
#define llong long long
#define ldouble long double
#define uint unsigned int
#define ulong unsigned long long
 
using namespace std;
 
void solve() {
    int n; cin >> n;
    vector<vector<int>> W(n, vector<int>(n));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            cin >> W[i][j];
        }
    }
 
    vector<vector<int>> dist[2];
    dist[0] = dist[1] = W;
    bool prev = 0;
    constexpr int NUM_THREADS = 16;
    int threads = min(NUM_THREADS, n);
    int k = 0;
 
    auto relax = [&](int start) {
        for (int i = start; i < n; i += threads) {
            for (int j = 0; j < n; j++) {
                dist[!prev][i][j] = min(dist[prev][i][j], dist[prev][i][k] + dist[prev][k][j]);
            }
        }
    };
 
    for (k = 0; k < n; k++) {
        vector<thread> T;
        for (int i = 0; i < threads; i++) T.emplace_back(relax, i);
        for (auto& t : T) t.join();
        prev = !prev;
    }
 
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            cout << dist[prev][i][j] << " ";
        }
        cout << "\n";
    }
}
 
int main() {
    ios_base::sync_with_stdio(false);
    cin.tie(nullptr); cout.tie(nullptr);
 
    solve();
 
    return 0;
}