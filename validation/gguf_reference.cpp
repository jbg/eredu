// Independent full-vocabulary GGUF acceptance through llama.cpp's public C API.
// Build against the exact llama.cpp revision recorded in the acceptance manifest.
#include <llama.h>
#include "gguf_visit_trace.h"
#include <ggml.h>
#include <ggml-backend.h>
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

static std::vector<llama_token> tokens(const char * text) {
    std::vector<llama_token> result;
    std::istringstream input(text);
    std::string word;
    while (std::getline(input, word, ',')) {
        size_t used = 0;
        const long value = std::stol(word, &used);
        if (used != word.size() || value < 0 || value > INT32_MAX) {
            throw std::runtime_error("invalid token ID");
        }
        result.push_back(static_cast<llama_token>(value));
    }
    return result;
}

static void write_u64(std::ostream & output, uint64_t value) {
    for (int byte = 0; byte < 8; ++byte) {
        output.put(static_cast<char>((value >> (byte * 8)) & 255));
    }
}

static std::string json_string(const std::string & value) {
    std::ostringstream output;
    output << '"';
    for (const unsigned char ch : value) {
        if (ch == '"' || ch == '\\') output << '\\' << ch;
        else if (ch < 32) {
            constexpr char digits[] = "0123456789abcdef";
            output << "\\u00" << digits[ch >> 4] << digits[ch & 15];
        } else output << ch;
    }
    output << '"';
    return output.str();
}

static void write_tokens(std::ostream & output, const std::vector<llama_token> & values) {
    output << '[';
    for (size_t index = 0; index < values.size(); ++index) {
        if (index) output << ',';
        output << values[index];
    }
    output << ']';
}

int main(int argc, char ** argv) {
    try {
        if (argc < 5) {
            throw std::runtime_error("usage: gguf_reference MODEL OUTPUT.safetensors PROMPT_IDS DECODE_IDS [cpu|gpu] [--single-row|--all-prefill|--activations|--greedy-activations] [--context-capacity=N]");
        }
        std::string mode;
        uint32_t capacity = 0;
        for (int i = 6; i < argc; ++i) {
            std::string_view option(argv[i]);
            constexpr std::string_view prefix = "--context-capacity=";
            if (option.substr(0, prefix.size()) == prefix && capacity == 0) {
                option.remove_prefix(prefix.size());
                const auto end = option.data() + option.size();
                const auto parsed = std::from_chars(option.data(), end, capacity);
                if (parsed.ec != std::errc{} || parsed.ptr != end || capacity == 0) {
                    throw std::runtime_error("context capacity must be a positive uint32");
                }
            } else if (mode.empty() && (option == "--single-row" || option == "--all-prefill" ||
                       option == "--activations" || option == "--greedy-activations")) {
                mode = option;
            } else {
                throw std::runtime_error("unknown or repeated reference option: " + std::string(option));
            }
        }
        const bool greedy_activations = mode == "--greedy-activations";
        const bool activations = mode == "--activations" || greedy_activations;
        const bool all_prefill = mode == "--all-prefill" || greedy_activations;
        visit_trace trace;
        trace.include_normalized_output = greedy_activations;
        const std::string device = argc >= 6 ? argv[5] : "cpu";
        if (device != "cpu" && device != "gpu") throw std::runtime_error("device must be cpu or gpu");
        auto prompt = tokens(argv[3]);
        auto decode = tokens(argv[4]);
        if (greedy_activations && (decode.size() != 1 || decode.front() == 0 || decode.front() > 128)) {
            throw std::runtime_error("greedy activation export requires a decode count from 1 to 128");
        }
        const size_t decode_count = greedy_activations ? decode.front() : decode.size();
        if (greedy_activations) decode.clear();
        if (prompt.empty()) throw std::runtime_error("prompt must not be empty");
        const auto positions = prompt.size() + decode_count;
        if (capacity == 0 && positions <= UINT32_MAX - 8) capacity = static_cast<uint32_t>(positions + 8);
        if (capacity < positions) throw std::runtime_error("context capacity is too small for the request");
        llama_backend_init();
        auto model_params = llama_model_default_params();
        model_params.n_gpu_layers = device == "gpu" ? -1 : 0;
        ggml_backend_dev_t cpu_only[] = {nullptr};
        if (device == "cpu") model_params.devices = cpu_only;
        using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
        Model model(llama_model_load_from_file(argv[1], model_params), llama_model_free);
        if (!model) throw std::runtime_error("llama.cpp could not load the artifact");
        const int vocabulary = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        for (const auto & input : {prompt, decode}) {
            for (const auto token : input) {
                if (token >= vocabulary) throw std::runtime_error("token outside vocabulary");
            }
        }
        auto context_params = llama_context_default_params();
        context_params.n_ctx = capacity;
        context_params.n_batch = static_cast<uint32_t>(prompt.size());
        context_params.n_ubatch = mode == "--single-row" ? 1 : context_params.n_batch;
        context_params.n_threads = 8;
        context_params.n_threads_batch = 8;
        context_params.type_k = GGML_TYPE_F32;
        context_params.type_v = GGML_TYPE_F32;
        if (device == "cpu") {
            context_params.offload_kqv = false;
            context_params.op_offload = false;
        }
        context_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        if (activations) {
            context_params.cb_eval = visit_trace::collect;
            context_params.cb_eval_user_data = &trace;
        }
        using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;
        Context context(llama_init_from_model(model.get(), context_params), llama_free);
        if (!context) throw std::runtime_error("llama.cpp could not create a context");
        std::vector<float> rows;
        std::vector<llama_token> greedy;
        const auto append = [&](std::vector<llama_token> & input, bool all_rows) {
            auto batch = llama_batch_get_one(input.data(), static_cast<int32_t>(input.size()));
            std::vector<int8_t> requested_logits;
            if (all_rows) {
                requested_logits.resize(input.size(), 1);
                batch.logits = requested_logits.data();
            }
            trace.invocation = greedy.size();
            trace.visit = 0;
            trace.armed = activations;
            if (llama_decode(context.get(), batch) != 0) {
                throw std::runtime_error("llama.cpp decode failed");
            }
            for (size_t index = 0; index < (all_rows ? input.size() : 1); ++index) {
                const float * row = llama_get_logits_ith(context.get(), all_rows ? static_cast<int32_t>(index) : -1);
                if (!row) throw std::runtime_error("llama.cpp did not return logits");
                rows.insert(rows.end(), row, row + vocabulary);
            }
            const float * last = rows.data() + rows.size() - vocabulary;
            greedy.push_back(static_cast<llama_token>(std::max_element(last, last + vocabulary) - last));
            if (trace.armed && (trace.invalid || trace.visit == 0)) {
                throw std::runtime_error("llama.cpp visit capture missing or exceeds the supported layout or budget");
            }
            trace.armed = false;
        };
        append(prompt, all_prefill);
        for (size_t index = 0; index < decode_count; ++index) {
            if (greedy_activations) decode.push_back(greedy.back());
            std::vector<llama_token> input{decode[index]};
            append(input, false);
        }
        const auto prefill_rows = all_prefill ? prompt.size() : 1;
        const uint64_t first_bytes = uint64_t(vocabulary) * prefill_rows * sizeof(float);
        const uint64_t total_bytes = uint64_t(rows.size()) * sizeof(float);
        std::ostringstream metadata;
        metadata << "{\"prefill.logits\":{\"dtype\":\"F32\",\"shape\":[" << prefill_rows << "," << vocabulary
                 << "],\"data_offsets\":[0," << first_bytes
                 << "]},\"decode.logits\":{\"dtype\":\"F32\",\"shape\":[" << decode.size()
                 << "," << vocabulary << "],\"data_offsets\":[" << first_bytes << ","
                 << total_bytes << "]}";
        trace.write_metadata(metadata, total_bytes);
        metadata << '}';
        auto header = metadata.str();
        header.append((8 - header.size() % 8) % 8, ' ');
        std::ofstream output(argv[2], std::ios::binary | std::ios::trunc);
        output.exceptions(std::ios::failbit | std::ios::badbit);
        write_u64(output, header.size());
        output.write(header.data(), static_cast<std::streamsize>(header.size()));
        const uint16_t endian = 1;
        if (*reinterpret_cast<const uint8_t *>(&endian) != 1) {
            throw std::runtime_error("reference exporter requires a little-endian host");
        }
        output.write(reinterpret_cast<const char *>(rows.data()), static_cast<std::streamsize>(total_bytes));
        trace.write_payload(output);
        output.close();
        auto report_path = std::filesystem::path(argv[2]);
        report_path.replace_extension(".json");
        std::ofstream report(report_path);
        report.exceptions(std::ios::failbit | std::ios::badbit);
        report << "{\"input\":{\"token_ids\":";
        write_tokens(report, prompt);
        report << "},\"output\":{\"fed_token_ids\":";
        write_tokens(report, decode);
        report << ",\"greedy_token_ids\":";
        write_tokens(report, greedy);
        report << ",\"tensor_file\":" << json_string(std::filesystem::path(argv[2]).filename().string())
               << "},\"reference\":{\"implementation\":\"llama.cpp\",\"device\":"
               << json_string(device) << ",\"requested_context_capacity\":" << capacity
               << ",\"context_capacity\":" << llama_n_ctx(context.get())
               << ",\"kv_dtype\":\"float32\",\"flash_attention\":false}}\n";
        report.close();
        context.reset();
        model.reset();
        llama_backend_free();
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
