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

        // XML live streaming check: Qwen4 `<tool_call><function=write>...</function></tool_call>` streams live!
        {
            qc::ToolCallLiveStreamer xml_streamer(8, {"write"});
            std::vector<std::string> xml_names;
            std::unordered_map<int, std::string> xml_args;
            int xml_deltas = 0;
            const std::string xml_payload =
                "<tool_call><function=write><parameter=path>a.txt</parameter>"
                "<parameter=content>Hello from live XML streaming with French accents: À propos!</parameter>"
                "</function></tool_call>";
            for (size_t pos = 0; pos < xml_payload.size(); ) {
                size_t end = std::min(xml_payload.size(), pos + 4);
                while (end < xml_payload.size() && (static_cast<unsigned char>(xml_payload[end]) & 0xC0) == 0x80) ++end;
                xml_streamer.feed(
                    xml_payload.substr(pos, end - pos),
                    [&](int, const std::string &, const std::string & fn) { xml_names.push_back(fn); },
                    [&](int idx, const std::string & d) {
                        ++xml_deltas;
                        check(is_valid_utf8(d), "Every streamed XML tool_call delta MUST be valid UTF-8");
                        xml_args[idx] += d;
                    });
                pos = end;
            }
            xml_streamer.finish([&](int idx, const std::string & d) { xml_args[idx] += d; });
            check(xml_names.size() == 1 && xml_names[0] == "write",
                  "Qwen4 XML tool call must stream live with function name 'write'");
            check(xml_deltas >= 3, "Long XML parameter must stream incrementally (zero idle silence)");
            qc::Json xj;
            check(qc::JsonParser(xml_args[0]).parse(xj) &&
                      xj.get("path")->as_str() == "a.txt" &&
                      xj.get("content")->as_str().find("À propos!") != std::string::npos,
                  "Assembled live-streamed Qwen4 XML arguments must parse cleanly as JSON");
        }

        // MiniCPM5 bare XML + CDATA live streaming check
        {
            qc::ToolCallLiveStreamer cpm_streamer(9, {"write", "bash"});
            std::vector<std::string> cpm_names;
            std::unordered_map<int, std::string> cpm_args;
            const std::string cpm_payload =
                "<function name=\"write\"><param name=\"path\">b.py</param>"
                "<param name=\"content\"><![CDATA[def hello():\n    return \"world\"\n]]></param></function>"
                "<function name=\"bash\"><param name=\"command\">pytest -q</param><param name=\"timeout\">true</param></function>";
            for (size_t pos = 0; pos < cpm_payload.size(); pos += 3) {
                cpm_streamer.feed(
                    cpm_payload.substr(pos, std::min<size_t>(3, cpm_payload.size() - pos)),
                    [&](int, const std::string &, const std::string & fn) { cpm_names.push_back(fn); },
                    [&](int idx, const std::string & d) { cpm_args[idx] += d; });
            }
            cpm_streamer.finish([&](int idx, const std::string & d) { cpm_args[idx] += d; });
            check(cpm_names.size() == 2 && cpm_names[0] == "write" && cpm_names[1] == "bash",
                  "MiniCPM5 multi-call XML must stream both write + bash live");
            qc::Json cj0, cj1;
            check(qc::JsonParser(cpm_args[0]).parse(cj0) &&
                      cj0.get("path")->as_str() == "b.py" &&
                      cj0.get("content")->as_str() == "def hello():\n    return \"world\"\n",
                  "MiniCPM5 CDATA XML tool call must unwrap CDATA cleanly");
            check(qc::JsonParser(cpm_args[1]).parse(cj1) &&
                      cj1.get("command")->as_str() == "pytest -q" &&
                      cj1.get("timeout")->type == qc::Json::Bool && cj1.get("timeout")->b,
                  "MiniCPM5 second XML call must preserve JSON booleans");
        }

        // Non-tool prose abort check: `<tool_call>hello` must NOT lock stream in silent suppression
        {
            qc::ToolCallLiveStreamer prose_streamer(10, {"write"});
            prose_streamer.feed(
                "<tool_call>not a real tool call",
                [&](int, const std::string &, const std::string &) {},
                [&](int, const std::string &) {});
            check(prose_streamer.aborted_non_tool() && !prose_streamer.any_started(),
                  "False-positive <tool_call> prose must set aborted_non_tool() so content flushes immediately");
            prose_streamer.reset_after_non_tool();
            check(!prose_streamer.aborted_non_tool(), "reset_after_non_tool must clear abort flag for later real calls");
        }
    }

    // 5. pi-ai / DSH Go compatibility: developer role, thinking object, reasoning object, tool_choice, reasoning replay
    {
        // 5a. role="developer" normalized to system + thinking={"type":"enabled"} + tool_choice="none"
        const auto dev_req = parse_json_or_die(R"json({
            "model": "quanta-local",
            "thinking": {"type": "enabled"},
            "tool_choice": "none",
            "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}],
            "messages": [
                {"role": "developer", "content": "You are a concise coding agent."},
                {"role": "user", "content": [{"type": "input_text", "text": "Who are you?"}]}
            ]
        })json");
        bool pre_dev = true;
        const std::string p_dev = qc::QuantaHttpServer<qc::NanbeigeEngine>::format_chat_prompt(tok, dev_req, pre_dev);
        check(!pre_dev, "thinking={type:enabled} must enable thinking mode (prefilled_text == false)");
        check(p_dev.find("<|im_start|>developer") == std::string::npos,
              "role=developer must be normalized to system in ChatML");
        check(p_dev.find("<|im_start|>system\nYou are a concise coding agent.<|im_end|>\n") != std::string::npos,
              "developer prompt must map cleanly into system block");
        check(p_dev.find("# Tools") == std::string::npos,
              "tool_choice=none must NOT inject # Tools even when tools array is present");
        check(p_dev.find("Who are you?") != std::string::npos,
              "content part with type=input_text must extract text cleanly");
        check(p_dev.ends_with("<|im_start|>assistant\n<think>\n"),
              "thinking={type:enabled} must open <think> block on Nanbeige/Qwen4/MiniCPM5");

        // 5b. thinking={"type":"disabled"} disables thinking; reasoning={"effort":"high"} enables it
        const auto th_off = parse_json_or_die(R"json({
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "hi"}]
        })json");
        bool pre_off = false;
        const std::string p_off = qc::QuantaHttpServer<qc::Qwen4ExpEngine>::format_chat_prompt(tok, th_off, pre_off);
        check(pre_off && p_off.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
              "thinking={type:disabled} must prefill empty </think>");

        const auto rs_on = parse_json_or_die(R"json({
            "reasoning": {"effort": "high"},
            "tool_choice": {"type": "function", "function": {"name": "read"}},
            "tools": [
                {"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}},
                {"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}
            ],
            "messages": [
                {"role": "developer", "content": "System.\n<cwd>\n/tmp\n</cwd>"},
                {"role": "assistant", "reasoning": "Prior thought.", "content": "Done."},
                {"role": "user", "content": "Read file"}
            ]
        })json");
        bool pre_rs = true;
        const std::string p_rs = qc::QuantaHttpServer<qc::MiniCpm5Engine>::format_chat_prompt(tok, rs_on, pre_rs);
        check(!pre_rs, "reasoning={effort:high} must enable thinking mode");
        check(p_rs.find("# Tools") < p_rs.find("\n<cwd>"),
              "developer role must still place # Tools before <cwd>");
        check(p_rs.find("\"name\":\"read\"") != std::string::npos && p_rs.find("\"name\":\"bash\"") == std::string::npos,
              "named tool_choice must filter injected tool schema to requested function");
        check(p_rs.find("<think>\nPrior thought.\n</think>\n\nDone.<|im_end|>\n") != std::string::npos,
              "assistant replay must read `reasoning` field in addition to `reasoning_content`");
    }

    // 5e. Nanbeige JSON tool-call key alias (`"function"` / `"parameters"` instead of `"name"` / `"arguments"`)
    {
        const std::string nb_raw =
            "<tool_call>\n{\"function\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"units\": \"metric\"}}\n</tool_call>";
        qc::ToolCallLiveStreamer live(901, {"get_weather"});
        std::string started_name;
        std::string streamed_args;
        for (size_t i = 0; i < nb_raw.size(); i += 3) {
            live.feed(nb_raw.substr(i, 3),
                [&](int, const std::string &, const std::string & fn) { started_name = fn; },
                [&](int, const std::string & chunk) { streamed_args += chunk; });
        }
        live.finish([&](int, const std::string & chunk) { streamed_args += chunk; });
        check(started_name == "get_weather", "Nanbeige `function` key must trigger live tool-call start");
        check(!live.aborted_non_tool(), "Nanbeige `function` JSON must not abort as non-tool");
        check(live.any_started() && live.streamed().size() == 1 && live.streamed()[0].completed,
              "Nanbeige live streamed tool call must complete");
        const auto args_j = parse_json_or_die(streamed_args);
        check(args_j.get("city") && args_j.get("city")->as_str() == "Paris",
              "Nanbeige live streamed arguments must preserve city=Paris");

        std::string clean;
        const auto parsed = qc::parse_tool_calls(nb_raw, clean, {"get_weather"});
        check(parsed.size() == 1 && parsed[0].name == "get_weather" && clean.empty(),
              "parse_tool_calls must parse Nanbeige `function` JSON key cleanly");

        const std::string alt_raw =
            "<tool_call>{\"tool_name\": \"read\", \"parameters\": {\"path\": \"a.txt\"}}</tool_call>";
        std::string clean_alt;
        const auto parsed_alt = qc::parse_tool_calls(alt_raw, clean_alt, {"read"});
        check(parsed_alt.size() == 1 && parsed_alt[0].name == "read" &&
                  parsed_alt[0].arguments_json.find("a.txt") != std::string::npos,
              "parse_tool_calls must accept `tool_name` + `parameters` aliases");
    }

    // 6. UTF-8 boundary flush stress test (every single byte offset)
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
