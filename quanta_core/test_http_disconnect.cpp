// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
// Regression suite for Tarkh Issue #36 (DSH Go / pi-ai long-prefill disconnect & queue fixes):
//  1) is_client_disconnected detects clean TCP FIN (EOF) when full-duplex (!allow_half_close)
//  2) is_client_disconnected preserves intentional shutdown(SHUT_WR) half-close when allow_half_close=true
//  3) is_client_disconnected detects TCP RST even when allow_half_close=true
//  4) Invalid fd returns true
#include "http_server.hpp"

#include <arpa/inet.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char * msg) {
    if (cond) ++g_pass;
    else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

bool make_tcp_pair(int & srv_conn, int & cli_conn) {
    int lst = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lst < 0) return false;
    int one = 1;
    ::setsockopt(lst, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (::bind(lst, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 || ::listen(lst, 4) != 0) {
        ::close(lst);
        return false;
    }
    socklen_t alen = sizeof(addr);
    ::getsockname(lst, reinterpret_cast<sockaddr *>(&addr), &alen);

    cli_conn = ::socket(AF_INET, SOCK_STREAM, 0);
    if (cli_conn < 0 || ::connect(cli_conn, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        ::close(lst);
        if (cli_conn >= 0) ::close(cli_conn);
        return false;
    }
    srv_conn = ::accept(lst, nullptr, nullptr);
    ::close(lst);
    return srv_conn >= 0;
}

} // namespace

int main() {
    using Srv = qc::QuantaHttpServer<qc::MiniCpm5Engine>;

    // 1. Invalid fd -> disconnected
    check(Srv::is_client_disconnected(-1, false), "fd=-1 must be disconnected");
    check(Srv::is_client_disconnected(-1, true), "fd=-1 allow_half_close must be disconnected");

    // 2. Live open TCP connection -> connected under both modes
    {
        int s = -1, c = -1;
        check(make_tcp_pair(s, c), "tcp pair 1");
        check(!Srv::is_peer_eof_or_err(s), "open socket must not be EOF");
        check(!Srv::is_client_disconnected(s, false), "open socket full-duplex must be connected");
        check(!Srv::is_client_disconnected(s, true), "open socket half-close mode must be connected");

        // 3. Peer closes cleanly (TCP FIN):
        //    - full-duplex mode MUST detect disconnect immediately
        //    - allow_half_close mode MUST NOT false-positive on FIN (preserves BT FRAME_HALF_CLOSE)
        ::shutdown(c, SHUT_WR);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        check(Srv::is_peer_eof_or_err(s), "FIN must be detected by is_peer_eof_or_err");
        check(Srv::is_client_disconnected(s, false), "FIN must trigger disconnect in full-duplex mode");
        check(!Srv::is_client_disconnected(s, true), "FIN must NOT false-positive when allow_half_close=true");
        ::close(c);
        ::close(s);
    }

    // 4. Peer sends TCP RST (SO_LINGER=0) -> disconnected under BOTH modes (even allow_half_close=true)
    {
        int s = -1, c = -1;
        check(make_tcp_pair(s, c), "tcp pair 2");
        struct linger lg {1, 0};
        ::setsockopt(c, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
        ::close(c);
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        check(Srv::is_client_disconnected(s, false), "RST must trigger disconnect in full-duplex mode");
        check(Srv::is_client_disconnected(s, true), "RST must trigger disconnect even when allow_half_close=true");
        ::close(s);
    }

    // 5. MiniCpm5DsparkDrafter sink-preserving bounded sliding ring invariant check
    {
        qc::MiniCpm5DsparkDrafter d;
        check(d.kv_sink() == 16, "DSpark KV must preserve 16 permanent attention sinks");
        check(d.kv_recent() == 1024, "DSpark KV recent window must be 1024 tokens");
        check(d.kv_window() == 1040, "DSpark KV total slots must be 1040 (16 sinks + 1024 recent)");
        bool sink_ok = true;
        for (int p = 0; p < 16; ++p) {
            if (qc::MiniCpm5DsparkDrafter::slot_for_pos(p) != p) sink_ok = false;
        }
        check(sink_ok, "DSpark sink positions [0..15] must map 1-to-1 to slots [0..15]");
        bool recent_disjoint = true;
        for (int p = 16; p < 32768; ++p) {
            const int s = qc::MiniCpm5DsparkDrafter::slot_for_pos(p);
            if (s < 16 || s >= 1040) { recent_disjoint = false; break; }
        }
        check(recent_disjoint, "DSpark recent positions [16..32767] must NEVER overwrite sink slots [0..15]");
    }

    std::printf("test_http_disconnect: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
