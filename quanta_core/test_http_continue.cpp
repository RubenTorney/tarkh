// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#include "http_server.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char * msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

size_t count_substr(const std::string & s, const std::string & sub) {
    size_t n = 0;
    size_t pos = 0;
    while ((pos = s.find(sub, pos)) != std::string::npos) {
        ++n;
        pos += sub.size();
    }
    return n;
}

qc::Json parse_json_or_die(const std::string & text) {
    qc::Json j;
    qc::JsonParser p(text);
    if (!p.parse(j) || j.type != qc::Json::Object) {
        std::fprintf(stderr, "FATAL: failed to parse test JSON: %s\n", text.c_str());
        std::exit(2);
    }
    return j;
}

qc::BpeTokenizer make_chatml_tok(bool with_think) {
    std::vector<std::string> toks = {"<|im_start|>", "<|im_end|>", "a"};
    std::vector<int32_t> specials = {0, 1};
    if (with_think) {
        toks.push_back("<think>");
        toks.push_back("</think>");
        specials.push_back(3);
        specials.push_back(4);
    }
    qc::BpeTokenizer tok;
    tok.load_from_memory(toks, {}, "qwen4", specials);
    return tok;
}

qc::BpeTokenizer make_inkling2_tok() {
    std::vector<std::string> toks = {
        "<|message_system|>",
        "<|message_user|>",
        "<|message_model|>",
        "<|content_text|>",
        "<|content_thinking|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
        "a",
    };
    qc::BpeTokenizer tok;
    tok.load_from_memory(toks, {}, "gpt2", {0, 1, 2, 3, 4, 5, 6});
    return tok;
}

} // namespace

int main() {
    const qc::BpeTokenizer tok_chatml_think = make_chatml_tok(true);
    const qc::BpeTokenizer tok_chatml_plain = make_chatml_tok(false);
    const qc::BpeTokenizer tok_inkling2 = make_inkling2_tok();

    // 1. Qwen4ExpEngine: continue_final_message=false closes assistant turn and opens a new assistant header
    {
        const auto req = parse_json_or_die(R"json({
            "model": "qwen4",
            "continue_final_message": false,
            "reasoning_effort": "none",
            "messages": [
                {"role": "user", "content": "Count to 5"},
                {"role": "assistant", "content": "1, 2, 3"}
            ]
        })json");
        bool prefilled = false;
        const std::string prompt =
            qc::QuantaHttpServer<qc::Qwen4ExpEngine>::format_chat_prompt(tok_chatml_think, req, prefilled);
        check(prefilled, "qwen4 false: prefilled_text should be true when reasoning_effort=none");
        check(prompt.find("1, 2, 3<|im_end|>\n") != std::string::npos,
              "qwen4 false: assistant message should be closed with <|im_end|>");
        check(count_substr(prompt, "<|im_start|>assistant") == 2,
              "qwen4 false: should emit a second <|im_start|>assistant header");
        check(prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
              "qwen4 false: should end with new assistant generation header");
    }

    // 2. Qwen4ExpEngine: continue_final_message=true keeps final assistant prefix open
    {
        const auto req = parse_json_or_die(R"json({
            "model": "qwen4",
            "continue_final_message": true,
            "add_generation_prompt": false,
            "reasoning_effort": "none",
            "messages": [
                {"role": "user", "content": "Count to 5"},
                {"role": "assistant", "content": "1, 2, 3"}
            ]
        })json");
        bool prefilled = false;
        const std::string prompt =
            qc::QuantaHttpServer<qc::Qwen4ExpEngine>::format_chat_prompt(tok_chatml_think, req, prefilled);
        check(prefilled, "qwen4 true: prefilled_text must be true to stream continued content (not reasoning)");
        check(prompt.ends_with("1, 2, 3"),
              "qwen4 true: prompt must end directly with assistant's partial content");
        check(prompt.find("1, 2, 3<|im_end|>") == std::string::npos,
              "qwen4 true: must NOT close final assistant turn with <|im_end|>");
        check(count_substr(prompt, "<|im_start|>assistant") == 1,
              "qwen4 true: must NOT emit duplicate <|im_start|>assistant header");
        check(prompt == "<|im_start|>user\nCount to 5<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n1, 2, 3",
              "qwen4 true: exact ChatML open assistant prefix mismatch");
    }

    // 3. Qwen4ExpEngine: continue_final_message=true via chat_template_kwargs + reasoning_content
    {
        const auto req = parse_json_or_die(R"json({
            "model": "qwen4",
            "chat_template_kwargs": {
                "continue_final_message": true,
                "enable_thinking": false
            },
            "messages": [
                {"role": "user", "content": "Explain gravity"},
                {"role": "assistant", "reasoning_content": "Start with Newton.", "content": "Gravity is a force"}
            ]
        })json");
        bool prefilled = false;
        const std::string prompt =
            qc::QuantaHttpServer<qc::Qwen4ExpEngine>::format_chat_prompt(tok_chatml_think, req, prefilled);
        check(prefilled, "qwen4 kwargs+reasoning: prefilled_text must be true");
        check(prompt.ends_with("<think>\nStart with Newton.\n</think>\n\nGravity is a force"),
              "qwen4 kwargs+reasoning: preserves reasoning prefix and ends with partial content");
        check(count_substr(prompt, "<|im_start|>assistant") == 1,
              "qwen4 kwargs+reasoning: single assistant header");
    }

    // 4. Qwen4ExpEngine: continue_final_message=true with unclosed <think> stays in thinking mode
    {
        const auto req = parse_json_or_die(R"json({
            "model": "qwen4",
            "continue_final_message": true,
            "messages": [
                {"role": "user", "content": "Solve x^2 = 9"},
                {"role": "assistant", "content": "<think>\nFirst note that 3*3"}
            ]
        })json");
        bool prefilled = true;
        const std::string prompt =
            qc::QuantaHttpServer<qc::Qwen4ExpEngine>::format_chat_prompt(tok_chatml_think, req, prefilled);
        check(!prefilled, "qwen4 unclosed <think>: prefilled_text must be false so generation stays in thinking");
        check(prompt.ends_with("<|im_start|>assistant\n<think>\nFirst note that 3*3"),
              "qwen4 unclosed <think>: ends directly with partial think block");
    }

    // 5. Qwen4ExpEngine: continue_final_message=true ignored when final message is role=="user"
    {
        const auto req = parse_json_or_die(R"json({
            "model": "qwen4",
            "continue_final_message": true,
            "reasoning_effort": "none",
            "messages": [
                {"role": "user", "content": "Hello"}
            ]
        })json");
        bool prefilled = false;
        const std::string prompt =
            qc::QuantaHttpServer<qc::Qwen4ExpEngine>::format_chat_prompt(tok_chatml_think, req, prefilled);
        check(prefilled, "qwen4 trailing user: prefilled_text should be true");
        check(prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
              "qwen4 trailing user: must still emit assistant header");
    }

    // 6. MiniCpm5Engine & NanbeigeEngine: multi-turn closes earlier assistant turn, keeps ONLY final assistant open
    {
        const auto req = parse_json_or_die(R"json({
            "model": "minicpm5",
            "continue_final_message": true,
            "reasoning_effort": "none",
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
                {"role": "user", "content": "Write a poem"},
                {"role": "assistant", "content": "Roses are red,"}
            ]
        })json");
        bool prefilled_cpm = false;
        const std::string p_cpm =
            qc::QuantaHttpServer<qc::MiniCpm5Engine>::format_chat_prompt(tok_chatml_think, req, prefilled_cpm);
        check(prefilled_cpm, "minicpm5 multi-turn: prefilled_text must be true");
        check(p_cpm.find("Hello!<|im_end|>\n") != std::string::npos,
              "minicpm5 multi-turn: earlier assistant turn must stay closed");
        check(p_cpm.ends_with("Roses are red,"),
              "minicpm5 multi-turn: must end directly with final partial assistant content");
        check(p_cpm.find("Roses are red,<|im_end|>") == std::string::npos,
              "minicpm5 multi-turn: final assistant turn must NOT have <|im_end|>");
        check(count_substr(p_cpm, "<|im_start|>assistant") == 2,
              "minicpm5 multi-turn: exactly 2 assistant headers (no 3rd duplicate)");

        bool prefilled_nb = false;
        const std::string p_nb =
            qc::QuantaHttpServer<qc::NanbeigeEngine>::format_chat_prompt(tok_chatml_think, req, prefilled_nb);
        check(prefilled_nb && p_nb == p_cpm,
              "nanbeige multi-turn: matches exact open assistant prefix");
    }

    // 7. Plain ChatML (no <think> token in vocab)
    {
        const auto req = parse_json_or_die(R"json({
            "model": "chatml-plain",
            "continue_final_message": true,
            "messages": [
                {"role": "user", "content": "Say hi"},
                {"role": "assistant", "content": "Hello wor"}
            ]
        })json");
        bool prefilled = false;
        const std::string prompt =
            qc::QuantaHttpServer<qc::Inkling2Engine>::format_chat_prompt(tok_chatml_plain, req, prefilled);
        check(prefilled, "plain ChatML true: prefilled_text must be true");
        check(prompt == "<|im_start|>user\nSay hi<|im_end|>\n<|im_start|>assistant\nHello wor",
              "plain ChatML true: exact open assistant prefix");
    }

    // 8. Non-ChatML Inkling2 template: continue_final_message=false vs true
    {
        const auto req_false = parse_json_or_die(R"json({
            "model": "inkling2",
            "continue_final_message": false,
            "reasoning_effort": "none",
            "messages": [
                {"role": "user", "content": "Capital of France?"},
                {"role": "assistant", "content": "The capital is"}
            ]
        })json");
        bool prefilled_f = false;
        const std::string p_false =
            qc::QuantaHttpServer<qc::Inkling2Engine>::format_chat_prompt(tok_inkling2, req_false, prefilled_f);
        check(prefilled_f, "inkling2 false: prefilled_text should be true when reasoning_effort=none");
        check(p_false.find("The capital is<|end_message|><|content_model_end_sampling|>") != std::string::npos,
              "inkling2 false: closes assistant turn with end_message + end_sampling");
        check(count_substr(p_false, "<|message_model|>") == 2,
              "inkling2 false: emits second <|message_model|> header");
        check(p_false.ends_with("<|message_model|><|content_text|>"),
              "inkling2 false: ends with new model text header");

        const auto req_true = parse_json_or_die(R"json({
            "model": "inkling2",
            "continue_final_message": true,
            "add_generation_prompt": false,
            "reasoning_effort": "none",
            "messages": [
                {"role": "user", "content": "Capital of France?"},
                {"role": "assistant", "content": "The capital is"}
            ]
        })json");
        bool prefilled_t = false;
        const std::string p_true =
            qc::QuantaHttpServer<qc::Inkling2Engine>::format_chat_prompt(tok_inkling2, req_true, prefilled_t);
        check(prefilled_t, "inkling2 true: prefilled_text must be true");
        check(p_true.ends_with("<|message_model|><|content_text|>The capital is"),
              "inkling2 true: ends directly with assistant's partial content");
        check(p_true.find("The capital is<|end_message|>") == std::string::npos,
              "inkling2 true: must NOT close final assistant turn with <|end_message|>");
        check(p_true.find("<|content_model_end_sampling|>") == std::string::npos,
              "inkling2 true: must NOT emit <|content_model_end_sampling|>");
        check(count_substr(p_true, "<|message_model|>") == 1,
              "inkling2 true: must NOT emit duplicate <|message_model|> header");
    }

    std::printf("test_http_continue: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
