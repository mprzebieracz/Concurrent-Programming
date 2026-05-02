#include <bits/stdc++.h>
 
using namespace std;
 
constexpr int N2 = 4000*4000;

short A[N2], B[N2];
int C[N2];
int n;
 
void work() {
    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            for (int k = 0; k < n; k++) {
                C[i * n + j] += (int)A[i * n + k] * B[j * n + k];
            }
        }
    }
}
 
int main() {
    ios_base::sync_with_stdio(0);
    cin.tie(0); cout.tie(0);
    cin >> n;
 
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            cin >> A[i * n + j];
        }
    }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            cin >> B[j * n + i];
        }
    }
 
    work();
 
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            cout << C[i * n + j] << " ";
        }
        cout << "\n";
    }
 
    return 0;
}