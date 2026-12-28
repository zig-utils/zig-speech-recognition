#include "zig_speech_recognition.h"

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check(int cond, const char *msg) {
    if (!cond) {
        fprintf(stderr, "C99 smoke check failed: %s (last_error=%s)\n", msg, zsr_last_error_v1());
        exit(1);
    }
}

int main(void) {
    check(zsr_version_v1() >= 100, "version >= 0.1.0");
    check(zsr_model_load_file_v1(NULL, 0, NULL) == ZSR_INVALID_ARGUMENT, "null argument rejection");

    zsr_model_t *model = NULL;
    check(zsr_model_new_synthetic_v1(&model) == ZSR_OK && model != NULL, "synthetic model init");

    char *info = NULL;
    size_t info_len = 0;
    check(zsr_model_info_v1(model, &info, &info_len) == ZSR_OK, "model info");
    check(info != NULL && info_len > 10 && strstr(info, "\"n_mels\":80") != NULL, "model info json");
    zsr_string_free_v1(info, info_len);

    float pcm[4000];
    for (size_t i = 0; i < 4000; ++i) {
        pcm[i] = 0.2f * sinf(2.0f * 3.14159265f * 440.0f * (float)i / 16000.0f);
    }

    zsr_transcribe_options_v1 opts = zsr_default_options_v1();
    check(opts.size == sizeof(opts), "native options size");
    if (sizeof(void *) == 8) {
        check(sizeof(opts) == 96 && offsetof(zsr_transcribe_options_v1, language) == 24 &&
              offsetof(zsr_transcribe_options_v1, draft_model) == 56 &&
              offsetof(zsr_transcribe_options_v1, speakers) == 64 &&
              offsetof(zsr_transcribe_options_v1, patience) == 80 &&
              offsetof(zsr_transcribe_options_v1, vad_speech_pad_ms) == 92, "64-bit option offsets");
    }
    opts.use_vad = 0;
    opts.threads = 1;

    {
        zsr_result_v1 *res = NULL;
        check(zsr_transcribe_pcm_f32_v1(model, pcm, 4000, 16000, 1, &opts, &res) == ZSR_OK, "transcribe pcm");
        check(res != NULL && res->json_len > 10 && res->duration_ms == 250, "result fields");
        zsr_result_free_v1(res);
    }

    zsr_extended_options_v1 extended = {0};
    extended.base = opts;
    extended.base.size = sizeof(extended);
    for (uint32_t mode = 1; mode <= 2; ++mode) {
        zsr_result_v1 *res = NULL;
        extended.result_mode = mode;
        check(zsr_transcribe_pcm_f32_v1(model, pcm, 4000, 16000, 1, &extended.base, &res) == ZSR_OK, "result mode");
        check((res->json_len != 0) == (mode == 1), "single representation");
        char *json = NULL;
        size_t len = 0;
        check(zsr_result_format_v1(res, "verbose_json", 12, 42, 0, &json, &len) == ZSR_OK && len > 10, "render on demand");
        zsr_string_free_v1(json, len);
        zsr_result_free_v1(res);
    }

    zsr_stream_t *stream = NULL;
    check(zsr_stream_new_v1(model, 500, &stream) == ZSR_OK && stream != NULL, "stream init");

    zsr_stream_update_v1 *upd = NULL;
    check(zsr_stream_push_pcm_f32_v1(stream, pcm, 4000, &upd) == ZSR_OK && upd != NULL, "stream push");
    check(upd->audio_cursor_ms == 250, "stream cursor");
    zsr_stream_update_free_v1(upd);

    upd = NULL;
    check(zsr_stream_flush_v1(stream, &upd) == ZSR_OK && upd != NULL, "stream flush");
    zsr_stream_update_free_v1(upd);
    zsr_stream_free_v1(stream);

    zsr_model_free_v1(model);
    return 0;
}
