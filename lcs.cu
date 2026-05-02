#include <bits/stdc++.h>
#include "moderngpu/transform.hxx"
#include "moderngpu/memory.hxx"
#include <cuda_runtime.h>
 
using namespace std;
 
 
int lcs_mgpu(const vector<char>& a, const vector<char>& b) {
    int n = a.size(), m = b.size(); // n >= m
    if (m == 0) return 0;
 
    mgpu::standard_context_t context(false);
 
    auto md_a = to_mem(a, context);
    auto md_b = to_mem(b, context);
    char * d_a = md_a.data();
    char * d_b = md_b.data();
 
    int max_len = n + 1;
    vector<mgpu::mem_t<int>> diags;
    diags.emplace_back(max_len, context);
    diags.emplace_back(max_len, context);
    diags.emplace_back(max_len, context);
 
    cudaMemset(diags[0].data(), 0, max_len * sizeof(int));
    cudaMemset(diags[1].data(), 0, max_len * sizeof(int));
    cudaMemset(diags[2].data(), 0, max_len * sizeof(int));
 
    for (int k = 2; k <= m + n; k++) {
        int * d_curr = diags[k % 3].data();
        int * d_prev1 = diags[(k - 1) % 3].data();
        int * d_prev2 = diags[(k - 2) % 3].data();
 
        int start = max(1, k - m);
        int end = min(k - 1, n);
        int diag_len = end - start + 1;
 
        mgpu::transform([=] MGPU_DEVICE(int index) {
            int i = start + index;
            int j = k - i;
 
            if (i <= 0 || i > n || j <= 0 || j > m) {
                return;
            }
 
            int up = d_prev1[i];
            int left = d_prev1[i - 1];
            int diag = d_prev2[i - 1];
 
            if (d_a[i - 1] == d_b[j - 1]) d_curr[i] = diag + 1;
            else d_curr[i] = max(up, left);
        }, diag_len, context);
    }
 
    context.synchronize();
 
    int * d_result = diags[(m + n) % 3].data();
    int h_result;
 
    cudaMemcpy(&h_result, &d_result[n], sizeof(int), cudaMemcpyDeviceToHost);
    return h_result;
}
 
 
void solve() {
    string sa, sb;
    cin >> sa >> sb;
    vector<char> a(sa.begin(), sa.end());
    vector<char> b(sb.begin(), sb.end());
    if (a.size() < b.size()) swap(a, b);
 
    cout << lcs_mgpu(a, b) << '\n';
}
 
int main() {
    ios_base::sync_with_stdio(false);
    cin.tie(nullptr);
 
    int t; cin >> t;
    while (t--) solve();
 
    return 0;
}