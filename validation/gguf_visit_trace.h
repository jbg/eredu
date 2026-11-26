// Bounded logical decoder activation export shared by the llama.cpp probes.
#pragma once
#include <ggml.h>
#include <ggml-backend.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <ostream>
#include <vector>

struct visit_trace {
    struct activation {
        size_t invocation;
        size_t visit;
        int64_t tokens;
        int64_t width;
        std::vector<float> values;
    };
    std::vector<activation> values;
    size_t invocation = 0;
    size_t visit = 0;
    size_t remaining_bytes = 64 * 1024 * 1024;
    bool include_normalized_output = false;
    bool armed = false;
    bool invalid = false;

    uint64_t write_metadata(std::ostream & output, uint64_t offset) const {
        for (const auto & capture : values) {
            const auto end = offset + capture.values.size() * sizeof(float);
            output << ",\"activations." << capture.invocation << '.' << capture.visit
                   << "\":{\"dtype\":\"F32\",\"shape\":[1," << capture.tokens << ',' << capture.width
                   << "],\"data_offsets\":[" << offset << ',' << end << "]}";
            offset = end;
        }
        return offset;
    }

    void write_payload(std::ostream & output) const {
        for (const auto & capture : values) {
            output.write(reinterpret_cast<const char *>(capture.values.data()),
                         static_cast<std::streamsize>(capture.values.size() * sizeof(float)));
        }
    }

    static bool collect(ggml_tensor * tensor, bool ask, void * data) {
        auto & trace = *static_cast<visit_trace *>(data);
        if (ask) {
            const char * name = ggml_get_name(tensor);
            if (!trace.armed) return false;
            if (trace.include_normalized_output && std::strcmp(name, "result_norm") == 0) return true;
            if (std::strncmp(name, "l_out-", 6) != 0) return false;
            const char * index = name + 6;
            const size_t digits = std::strspn(index, "0123456789");
            return digits != 0 && index[digits] == '\0';
        }
        const size_t bytes = ggml_nbytes(tensor);
        if (tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor)
            || tensor->ne[2] != 1 || tensor->ne[3] != 1 || bytes > trace.remaining_bytes) {
            trace.invalid = true;
            return false;
        }
        trace.remaining_bytes -= bytes;
        const auto visit = trace.visit++;
        auto capture = std::find_if(trace.values.begin(), trace.values.end(), [&](const auto & value) {
            return value.invocation == trace.invocation && value.visit == visit;
        });
        if (capture == trace.values.end()) {
            trace.values.push_back({trace.invocation, visit, 0, tensor->ne[0], {}});
            capture = std::prev(trace.values.end());
        }
        if (capture->width != tensor->ne[0]) {
            trace.invalid = true;
            return false;
        }
        const auto start = capture->values.size();
        capture->tokens += tensor->ne[1];
        capture->values.resize(start + bytes / sizeof(float));
        ggml_backend_tensor_get(tensor, capture->values.data() + start, 0, bytes);
        return true;
    }
};
