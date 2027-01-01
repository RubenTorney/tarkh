// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
// Regression suite for Tarkh Issue #36 (DSH Go / pi-ai long-prefill disconnect & queue fixes):
//  1) is_client_disconnected detects clean TCP FIN (EOF) when full-duplex (!allow_half_close)
//  2) is_client_disconnected preserves intentional shutdown(SHUT_WR) half-close when allow_half_close=true
//  3) is_client_disconnected detects TCP RST even when allow_half_close=true
//  4) Invalid fd returns true
#include "http_server.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#if !defined(_WIN32)
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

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

bool make_tcp_pair(qc::qc_socket_t & srv_conn, qc::qc_socket_t & cli_conn) {
    qc::qc_socket_t lst = static_cast<qc::qc_socket_t>(::socket(AF_INET, SOCK_STREAM, 0));
    if (lst < 0) return false;
    qc::qc_setsockopt_int(lst, SOL_SOCKET, SO_REUSEADDR, 1);
    sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (::bind(lst, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 || ::listen(lst, 4) != 0) {
        qc::qc_close_socket(lst);
        return false;
    }
    socklen_t alen = sizeof(addr);
    ::getsockname(lst, reinterpret_cast<sockaddr *>(&addr), &alen);

    cli_conn = static_cast<qc::qc_socket_t>(::socket(AF_INET, SOCK_STREAM, 0));
    if (cli_conn < 0 || ::connect(cli_conn, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        qc::qc_close_socket(lst);
        if (cli_conn >= 0) qc::qc_close_socket(cli_conn);
        return false;
    }
    srv_conn = static_cast<qc::qc_socket_t>(::accept(lst, nullptr, nullptr));
    qc::qc_close_socket(lst);
    return srv_conn >= 0;
}

} // namespace

int main() {
    qc::win_ensure_wsa();
    using Srv = qc::QuantaHttpServer<qc::MiniCpm5Engine>;

    // 1. Invalid fd -> disconnected
    check(Srv::is_client_disconnected(qc::QC_INVALID_SOCKET, false), "fd=-1 must be disconnected");
    check(Srv::is_client_disconnected(qc::QC_INVALID_SOCKET, true), "fd=-1 allow_half_close must be disconnected");

    // 2. Live open TCP connection -> connected under both modes
    {
        qc::qc_socket_t s = qc::QC_INVALID_SOCKET, c = qc::QC_INVALID_SOCKET;
        check(make_tcp_pair(s, c), "tcp pair 1");
        check(!Srv::is_peer_eof_or_err(s), "open socket must not be EOF");
        check(!Srv::is_client_disconnected(s, false), "open socket full-duplex must be connected");
        check(!Srv::is_client_disconnected(s, true), "open socket half-close mode must be connected");

        // 3. Peer closes cleanly (TCP FIN):
        //    - full-duplex mode MUST detect disconnect immediately
        //    - allow_half_close mode MUST NOT false-positive on FIN (preserves BT FRAME_HALF_CLOSE)
#if defined(_WIN32)
        ::shutdown(static_cast<SOCKET>(c), SD_SEND);
#else
        ::shutdown(c, SHUT_WR);
#endif
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        check(Srv::is_peer_eof_or_err(s), "FIN must be detected by is_peer_eof_or_err");
        check(Srv::is_client_disconnected(s, false), "FIN must trigger disconnect in full-duplex mode");
        check(!Srv::is_client_disconnected(s, true), "FIN must NOT false-positive when allow_half_close=true");
        qc::qc_close_socket(c);
        qc::qc_close_socket(s);
    }

    // 4. Peer sends TCP RST (SO_LINGER=0) -> disconnected under BOTH modes (even allow_half_close=true)
    {
        qc::qc_socket_t s = qc::QC_INVALID_SOCKET, c = qc::QC_INVALID_SOCKET;
        check(make_tcp_pair(s, c), "tcp pair 2");
        struct linger lg {1, 0};
        ::setsockopt(c, SOL_SOCKET, SO_LINGER, reinterpret_cast<const char *>(&lg), sizeof(lg));
        qc::qc_close_socket(c);
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        check(Srv::is_client_disconnected(s, false), "RST must trigger disconnect in full-duplex mode");
        check(Srv::is_client_disconnected(s, true), "RST must trigger disconnect even when allow_half_close=true");
        qc::qc_close_socket(s);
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

    // 6. OpenAI `stop` sequence parser & stream-safe StopSequenceMatcher regression checks
    {
        qc::Json req_str, req_arr, req_null;
        qc::JsonParser(R"({"stop":"4"})").parse(req_str);
        qc::JsonParser(R"({"stop":["\n\n","END","","END"]})").parse(req_arr);
        qc::JsonParser(R"({"stop":null})").parse(req_null);
        auto s_str = qc::parse_stop_sequences_json(req_str);
        auto s_arr = qc::parse_stop_sequences_json(req_arr);
        auto s_null = qc::parse_stop_sequences_json(req_null);
        check(s_str.size() == 1 && s_str[0] == "4", "parse string stop");
        check(s_arr.size() == 2 && s_arr[0] == "\n\n" && s_arr[1] == "END", "parse deduped array stop");
        check(s_null.empty(), "parse null stop");

        // Single-byte stop ("4") must have zero holdback and strip match + suffix mid-token
        qc::StopSequenceMatcher m1({"4"});
        std::string em;
        check(!m1.feed("1, 2, 3, ", em) && em == "1, 2, 3, ", "1-char stop must emit immediately without holdback");
        check(m1.feed("345", em) && em == "3" && m1.triggered(), "1-char stop must emit prefix before match and strip rest");

        // Multi-token split stop ("END_NOW") must hold partial prefix and NEVER leak it
        qc::StopSequenceMatcher m2({"END_NOW"});
        std::string acc2;
        check(!m2.feed("hello END", em) && em == "hello ", "multi-char stop must hold matching suffix prefix");
        acc2 += em;
        check(m2.feed("_NOW world", em) && em.empty() && m2.triggered(), "multi-char stop must trigger across token split");
        acc2 += em + m2.flush_remaining();
        check(acc2 == "hello ", "multi-char stop must never leak held prefix");

        // False-alarm partial prefix must flush completely once diverged
        qc::StopSequenceMatcher m3({"END_NOW"});
        std::string acc3;
        check(!m3.feed("hello END", em), "false-alarm chunk 1 must not trigger");
        acc3 += em;
        check(!m3.feed("ING!", em), "false-alarm chunk 2 must not trigger");
        acc3 += em;
        acc3 += m3.flush_remaining();
        check(acc3 == "hello ENDING!", "false-alarm prefix must emit cleanly without data loss");

        // EOF flush of trailing partial prefix when no stop occurred
        qc::StopSequenceMatcher m4({"END_NOW"});
        std::string acc4;
        check(!m4.feed("hello EN", em) && em == "hello ", "partial prefix held before EOF");
        acc4 += em + m4.flush_remaining();
        check(acc4 == "hello EN", "EOF flush must preserve non-matching trailing prefix");

        // Earliest-match tie-break + UTF-8 boundary safety
        qc::StopSequenceMatcher m5({"BAR", "FOO"});
        check(m5.feed("xxFOOyyBAR", em) && em == "xx", "must cut at earliest stop match");

        qc::StopSequenceMatcher m6({"é!"});
        std::string acc6;
        check(!m6.feed("café", em), "UTF-8 chunk 1 must not trigger");
        acc6 += em;
        check(!m6.feed(" crème", em), "UTF-8 chunk 2 must not trigger");
        acc6 += em + m6.flush_remaining();
        check(acc6 == "café crème", "UTF-8 stop holdback must never split multi-byte codepoints");
    }

    // 7. Compile-time verification that all 3 flagship MoE engines expose layer-level prefill cancel hooks
    {
        auto dummy_cancel = [](void *) -> bool { return false; };
        static_assert(requires(qc::MiniCpm5Engine & e) { e.set_prefill_cancel(dummy_cancel, nullptr); e.prefill_cancelled(); },
                      "MiniCpm5Engine must support prefill cancel");
        static_assert(requires(qc::Qwen4ExpEngine & e) { e.set_prefill_cancel(dummy_cancel, nullptr); e.prefill_cancelled(); e.prefill_state_reset(); },
                      "Qwen4ExpEngine must support prefill cancel + state reset");
        static_assert(requires(qc::Inkling2Engine & e) { e.set_prefill_cancel(dummy_cancel, nullptr); e.prefill_cancelled(); e.prefill_state_reset(); },
                      "Inkling2Engine must support prefill cancel + state reset");
        check(true, "All 3 flagship MoE engines expose PrefillCancelGuard interface");
    }

    std::printf("test_http_disconnect: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
