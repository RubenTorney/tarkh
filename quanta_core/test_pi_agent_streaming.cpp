// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
// Regression suite for Tarkh v2.1.4 Instant Pi & Agentic Coding fixes:
//  1) Qwen4 multi-turn KV prefix identity (text + verbatim tool_call replay across turns)
//  2) Cross-directory invariant `# Tools` before dynamic `<cwd>`
//  3) Relaxed JSON tool_call recovery on raw-newline HTML `write` payloads + verbatim key order
//  4) Live incremental `ToolCallLiveStreamer` (token-by-token streaming + multi-call + XML fallback)
//  5) UTF-8 codepoint boundary safety (`clamp_utf8_boundary`) on French accents & emoji
#include "http_server.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

qc::Json parse_json_or_die(const std::string & s) {
    qc::Json j;
    qc::JsonParser p(s);
    if (!p.parse(j)) {
        std::fprintf(stderr, "FATAL: failed to parse JSON:\n%s\n", s.c_str());
        std::exit(2);
    }
    return j;
}

qc::BpeTokenizer make_qwen4_tok() {
    std::vector<std::string> toks = {"<|im_start|>", "<|im_end|>", "a", "<think>", "</think>"};
    std::vector<int32_t> specials = {0, 1, 3, 4};
    qc::BpeTokenizer tok;
    tok.load_from_memory(toks, {}, "qwen4", specials);
    return tok;
}

bool is_valid_utf8(const std::string & s) {
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) { ++i; continue; }
        size_t need = 0;
        if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else return false;
        if (i + need > s.size()) return false;
        for (size_t k = 1; k < need; ++k) {
            if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) return false;
        }
        i += need;
    }
    return true;
}

} // namespace

int main() {
    const auto tok = make_qwen4_tok();

    // 1. Qwen4 multi-turn KV prefix identity (text turn + verbatim tool_call replay)
    {
        const auto turn1_req = parse_json_or_die(R"json({
            "reasoning_effort": "none",
            "tools": [{"type": "function", "function": {"name": "write", "parameters": {"type": "object"}}}],
            "messages": [
                {"role": "system", "content": "You are pi.\n<cwd>\n/home/ruben/proj\n</cwd>"},
                {"role": "user", "content": "yo"}
            ]
        })json");
        bool pre1 = false;
        const std::string p1 = qc::QuantaHttpServer<qc::Qwen4ExpEngine>::format_chat_prompt(tok, turn1_req, pre1);
        const std::string turn1_gen = "Hey! Ready to code.";
        const std::string turn1_full_cached = p1 + turn1_gen + "<|im_end|>";

        const auto turn2_req = parse_json_or_die(R"json({
            "reasoning_effort": "none",
            "tools": [{"type": "function", "function": {"name": "write", "parameters": {"type": "object"}}}],
            "messages": [
                {"role": "system", "content": "You are pi.\n<cwd>\n/home/ruben/proj\n</cwd>"},
                {"role": "user", "content": "yo"},
                {"role": "assistant", "content": "Hey! Ready to code."},
                {"role": "user", "content": "Create index.html"}
            ]
        })json");
        bool pre2 = false;
        const std::string p2 = qc::QuantaHttpServer<qc::Qwen4ExpEngine>::format_chat_prompt(tok, turn2_req, pre2);
        check(p2.rfind(turn1_full_cached, 0) == 0,
              "Qwen4 Turn 2 prompt MUST start bit-for-bit identically with Turn 1 cached prefix (line 962 fix)");

        // Simulate Turn 2 generating a write tool_call with path BEFORE content (non-alphabetical)
        const std::string turn2_raw_tc =
            "<tool_call>\n{\"name\": \"write\", \"arguments\": {\"path\": \"index.html\", \"content\": \"<h1>Foot</h1>\"}}\n</tool_call>";
        std::string clean2;
        auto calls2 = qc::parse_tool_calls(turn2_raw_tc, clean2, {"write", "bash"});
        check(calls2.size() == 1, "parse_tool_calls should parse Turn 2 write call");
        check(calls2[0].raw_block == turn2_raw_tc, "raw_block must match verbatim generated tool_call");
        check(calls2[0].arguments_json.find("\"path\"") < calls2[0].arguments_json.find("\"content\""),
              "verbatim arguments_json must preserve key order (path before content)");

        std::unordered_map<std::string, std::string> raw_map;
        raw_map["call_2_0"] = calls2[0].raw_block;
        const std::string turn2_full_cached = p2 + turn2_raw_tc + "<|im_end|>";

        // Turn 3: Pi echoes assistant tool_call with alphabetically reordered arguments + tool result
        const auto turn3_req = parse_json_or_die(R"json({
            "reasoning_effort": "none",
            "tools": [{"type": "function", "function": {"name": "write", "parameters": {"type": "object"}}}],
            "messages": [
                {"role": "system", "content": "You are pi.\n<cwd>\n/home/ruben/proj\n</cwd>"},
                {"role": "user", "content": "yo"},
                {"role": "assistant", "content": "Hey! Ready to code."},
                {"role": "user", "content": "Create index.html"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "call_2_0", "type": "function", "function": {"name": "write", "arguments": "{\"content\":\"<h1>Foot</h1>\",\"path\":\"index.html\"}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_2_0", "content": "Successfully wrote to index.html"}
            ]
        })json");
        bool pre3 = false;
        const std::string p3 = qc::QuantaHttpServer<qc::Qwen4ExpEngine>::format_chat_prompt(
            tok, turn3_req, pre3, nullptr, nullptr, &raw_map);
        check(p3.rfind(turn2_full_cached, 0) == 0,
              "Qwen4 Turn 3 prompt MUST start bit-for-bit identically with Turn 2 tool_call cached prefix!");
    }

    // 2. Cross-directory `# Tools` placed BEFORE `<cwd>`
    {
        const auto req_a = parse_json_or_die(R"json({
            "reasoning_effort": "none",
            "tools": [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}],
            "messages": [
                {"role": "system", "content": "You are pi.\n<cwd>\n/home/ruben/project_alpha\n</cwd>"},
                {"role": "user", "content": "hi"}
            ]
        })json");
        const auto req_b = parse_json_or_die(R"json({
            "reasoning_effort": "none",
            "tools": [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}],
            "messages": [
                {"role": "system", "content": "You are pi.\n<cwd>\n/home/ruben/project_beta\n</cwd>"},
                {"role": "user", "content": "hi"}
            ]
        })json");
        bool pa = false, pb = false;
        const std::string sa = qc::QuantaHttpServer<qc::Qwen4ExpEngine>::format_chat_prompt(tok, req_a, pa);
        const std::string sb = qc::QuantaHttpServer<qc::Qwen4ExpEngine>::format_chat_prompt(tok, req_b, pb);
        const size_t tools_pos = sa.find("# Tools");
        const size_t cwd_pos = sa.find("\n<cwd>");
        check(tools_pos != std::string::npos && cwd_pos != std::string::npos && tools_pos < cwd_pos,
              "# Tools must appear BEFORE <cwd>");
        check(sa.substr(0, cwd_pos) == sb.substr(0, cwd_pos),
              "Preamble + # Tools prefix must be 100% identical across different project directories");
    }

    // 3. Relaxed JSON recovery on raw unescaped newlines inside HTML `write` tool_call (exact 14:02 failure pattern)
    {
        const std::string raw_nl_html =
            "<tool_call>\n"
            "{\"name\": \"write\", \"arguments\": {\"path\": \"index.html\", \"content\": \"<!DOCTYPE html>\n"
            "<html lang=\\\"fr\\\">\n"
            "<style>\n"
            "  nav ul li {\n"
            "    display: inline-block;\n"
            "  }\n"
            "</style>\n"
            "<body><h1>À propos · Découvrez les conditions générales</h1></body>\n"
            "</html>\",}}\n"
            "</tool_call>";
        std::string clean;
        auto calls = qc::parse_tool_calls(raw_nl_html, clean, {"write", "edit", "bash", "read"});
        check(calls.size() == 1, "Relaxed parse_tool_calls MUST recover raw-newline HTML + trailing comma");
        if (calls.size() == 1) {
            check(calls[0].name == "write", "Recovered tool name must be 'write'");
            qc::Json args_j;
            qc::JsonParser ap(calls[0].arguments_json);
            check(ap.parse(args_j) && args_j.type == qc::Json::Object,
                  "Recovered arguments_json must be valid strict JSON");
            if (args_j.type == qc::Json::Object) {
                check(args_j.get("path") && args_j.get("path")->as_str() == "index.html",
                      "Recovered path must be index.html");
                check(args_j.get("content") &&
                          args_j.get("content")->as_str().find("À propos · Découvrez les conditions générales") != std::string::npos,
                      "Recovered HTML content must preserve French UTF-8 accents intact");
            }
        }
    }

    // 4. Live incremental ToolCallLiveStreamer (3-byte chunks simulating token streaming)
    {
        qc::ToolCallLiveStreamer streamer(7, {"write", "bash"});
        const std::string payload =
            "<tool_call>\n"
            "{\"name\": \"write\", \"arguments\": {\"path\": \"foot.html\", \"content\": \"<h1>À propos du foot\nDécouvrez l'équipe</h1>\"}}\n"
            "</tool_call>\n"
            "<tool_call>\n"
            "{\"name\": \"bash\", \"arguments\": {\"command\": \"ls -la\"}}\n"
            "</tool_call>";
        std::vector<std::string> started_ids, started_names;
        std::unordered_map<int, std::string> assembled;
        int delta_events = 0;

        for (size_t pos = 0; pos < payload.size(); ) {
            // Feed in small UTF-8-aligned token chunks (~3-5 bytes)
            size_t end = std::min(payload.size(), pos + 4);
            while (end < payload.size() && (static_cast<unsigned char>(payload[end]) & 0xC0) == 0x80) ++end;
            std::string piece = payload.substr(pos, end - pos);
            pos = end;
            streamer.feed(
                piece,
                [&](int /*idx*/, const std::string & cid, const std::string & fn) {
                    started_ids.push_back(cid);
                    started_names.push_back(fn);
                },
                [&](int idx, const std::string & d) {
                    ++delta_events;
                    check(is_valid_utf8(d), "Every streamed tool_call argument delta MUST be valid UTF-8");
                    assembled[idx] += d;
                });
        }
        streamer.finish([&](int idx, const std::string & d) { assembled[idx] += d; });

        check(streamer.streamed_count() == 2, "Live streamer must stream BOTH sequential tool calls");
        check(started_ids.size() == 2 && started_ids[0] == "call_7_0" && started_ids[1] == "call_7_1",
              "Unique monotonic call IDs call_7_0 and call_7_1");
        check(started_names.size() == 2 && started_names[0] == "write" && started_names[1] == "bash",
              "Streamed tool names write + bash");
        check(delta_events >= 3, "write tool_call must stream incrementally in multiple deltas (zero freeze)");

        qc::Json j0, j1;
        check(qc::JsonParser(assembled[0]).parse(j0) && j0.get("path")->as_str() == "foot.html" &&
                  j0.get("content")->as_str().find("À propos du foot\nDécouvrez") != std::string::npos,
              "Assembled live-streamed write arguments must parse as valid JSON with sanitized newline & intact UTF-8");
        check(qc::JsonParser(assembled[1]).parse(j1) && j1.get("command")->as_str() == "ls -la",
              "Assembled live-streamed 2nd call (bash) must parse cleanly");

        // XML fallback check: must stay dormant so end-of-turn parse_tool_calls handles XML
        qc::ToolCallLiveStreamer xml_streamer(8, {"write"});
        int xml_starts = 0;
        xml_streamer.feed(
            "<tool_call><function=write><parameter=path>a.txt</parameter></function></tool_call>",
            [&](int, const std::string &, const std::string &) { ++xml_starts; },
            [&](int, const std::string &) {});
        check(xml_starts == 0 && !xml_streamer.any_started(),
              "XML tool calls must cleanly fall back to end-of-turn parser");
    }

    // 5. UTF-8 boundary flush stress test (every single byte offset)
    {
        const std::string fr = "À propos — Découvrez les conditions générales 🚀 fin";
        for (size_t cut = 0; cut <= fr.size(); ++cut) {
            const size_t safe = qc::clamp_utf8_boundary(fr, cut);
            check(safe <= cut, "clamp_utf8_boundary must never exceed requested cut");
            check(is_valid_utf8(fr.substr(0, safe)), "Left slice must always be valid UTF-8");
            check(is_valid_utf8(fr.substr(safe)), "Right slice must always be valid UTF-8");
        }
    }

    if (g_failures > 0) {
        std::fprintf(stderr, "test_pi_agent_streaming FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("test_pi_agent_streaming PASS (multi-turn Qwen4 KV + verbatim tool replay + cross-cwd Tools + relaxed HTML JSON + live delta.tool_calls + UTF-8 boundaries verified!)\n");
    return 0;
}
