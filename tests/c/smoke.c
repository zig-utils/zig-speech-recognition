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

static uint32_t empty_reader(void *ctx, uint8_t *dst, uint32_t capacity) {
    (void)dst;
    (void)capacity;
    return ctx ? UINT32_MAX : 0;
}

struct input {
    const uint8_t *bytes;
    size_t left;
    size_t delivered;
};

static uint32_t read_audio(void *ctx, uint8_t *dst, uint32_t capacity) {
    struct input *src = ctx;
    size_t n = src->left < capacity ? src->left : capacity;
    memcpy(dst, src->bytes, n);
    src->bytes += n;
    src->left -= n;
    return (uint32_t)n;
}

static bool count_segment(void *ctx, const char *line, size_t len) {
    check(line && len, "nonempty segment");
    ((struct input *)ctx)->delivered++;
    return true;
}

int main(void) {
    uint32_t offsets[38] = {999};
    check(zsr_options_layout_v1(NULL, 0) == 38, "query option layout");
    check(zsr_options_layout_v1(offsets, 37) == 38 && offsets[0] == 999, "short buffer unchanged");
    check(zsr_options_layout_v1(offsets, 38) == 38 && offsets[0] == 0 &&
          offsets[30] == offsetof(zsr_quality_options_v1, flags) &&
          offsets[34] == sizeof(zsr_transcribe_options_v1) &&
          offsets[35] == sizeof(zsr_extended_options_v1) &&
          offsets[36] == sizeof(zsr_present_options_v1) &&
          offsets[37] == sizeof(zsr_quality_options_v1), "native option offsets and sizes");
    check(zsr_version_v1() >= 100, "version >= 0.1.0");
    check(zsr_model_load_file_v1(NULL, 0, NULL) == ZSR_INVALID_ARGUMENT, "null argument rejection");

    char *sentinel = (char *)"sentinel";
    size_t sentinel_len = 44;
    check(zsr_model_info_v1(NULL, &sentinel, &sentinel_len) == ZSR_INVALID_ARGUMENT &&
          !sentinel && !sentinel_len, "failed outputs cleared");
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
        check(sizeof(zsr_extended_options_v1)==112 && offsetof(zsr_extended_options_v1,seed)==96 &&
              offsetof(zsr_extended_options_v1,track_id)==108 && sizeof(zsr_present_options_v1)==120 &&
              offsetof(zsr_present_options_v1,present)==112, "extended layout");
        check(sizeof(zsr_result_v1)==80 && offsetof(zsr_result_v1,json)==32 &&
              offsetof(zsr_result_v1,segment_count)==72 && sizeof(zsr_stream_update_v1)==40 &&
              offsetof(zsr_stream_update_v1,audio_cursor_ms)==32,"result and stream layout");
        check(sizeof(opts) == 96 && offsetof(zsr_transcribe_options_v1, language) == 24 &&
              offsetof(zsr_transcribe_options_v1, draft_model) == 56 &&
              offsetof(zsr_transcribe_options_v1, speakers) == 64 &&
              offsetof(zsr_transcribe_options_v1, patience) == 80 &&
              offsetof(zsr_transcribe_options_v1, vad_speech_pad_ms) == 92, "64-bit option offsets");
    }
    opts.use_vad = 0;
    opts.threads = 1;
    check(zsr_max_threads_v1() >= 1, "thread capability");
    check(zsr_validate_options_v1(model, &opts) == ZSR_OK, "validate session without audio");
    {
        zsr_quality_options_v1 q = {0};
        if (sizeof(void *) == 8) check(sizeof q == 136 && offsetof(zsr_quality_options_v1, flags) == 120, "quality layout");
        q.base.extended.base = opts;
        q.base.extended.base.size = sizeof q;
        q.flags = ZSR_HAS_COMPRESSION | ZSR_HAS_NO_SPEECH | ZSR_HAS_LOGPROB | ZSR_STRICT_WAVE;
        check(zsr_validate_options_v1(model, &q.base.extended.base) != ZSR_OK, "invalid compression");
        q.compression_ratio_threshold = 2.4f;
        check(zsr_validate_options_v1(model, &q.base.extended.base) == ZSR_OK, "explicit zero thresholds");
        q.flags |= ZSR_CARD_CODES;
        check(zsr_validate_options_v1(model, &q.base.extended.base) != ZSR_OK, "codes require cards");
        q.base.extended.base.redact = "card";
        check(zsr_validate_options_v1(model, &q.base.extended.base) == ZSR_OK, "card options");
    }
    opts.language = "";
    check(zsr_validate_options_v1(model, &opts) != ZSR_OK, "empty language cannot start a session");
    opts.language = NULL;
    {
        zsr_result_v1 *res = NULL;
        check(zsr_transcribe_reader_v1(model, model, empty_reader, NULL, &opts, &res) == ZSR_CANCELLED && !res, "cancelled reader");
        check(zsr_transcribe_reader_v1(model, NULL, empty_reader, NULL, &opts, &res) == ZSR_INVALID_AUDIO && !res, "empty reader");
    }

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

    /* 4000 little-endian mono frames at 16 kHz. */
    uint8_t wav[8044] = {
        'R','I','F','F',100,31,0,0,'W','A','V','E','f','m','t',' ',16,0,0,0,
        1,0,1,0,128,62,0,0,0,125,0,0,2,0,16,0,'d','a','t','a',64,31,0,0
    };
    for (size_t i = 0; i < 4000; ++i) wav[45 + i * 2] = (i % 64 < 32) ? 8 : 248;
    for (uint32_t mode = 0; mode <= 2; ++mode) {
        struct input input = { wav, sizeof wav, 0 };
        zsr_result_v1 *res = NULL;
        extended.result_mode = mode;
        check(zsr_transcribe_reader_v1(model, &input, read_audio, count_segment, &extended.base, &res) == ZSR_OK, "read wave");
        check(input.delivered > 0 && input.delivered == zsr_result_delivered_count_v1(res), "delivered count");
        char *json = NULL;
        size_t len = 0;
        check(zsr_result_format_v1(res, "verbose_json", 12, 0, 0, &json, &len) == ZSR_OK, "reader summary");
        char count[64];
        snprintf(count, sizeof count, "\"segment_count\":%zu,", input.delivered);
        check(strstr(json, count) != NULL, "formatted delivered count");
        zsr_string_free_v1(json, len);
        zsr_result_free_v1(res);
    }

    uint8_t list[48];
    memcpy(list, wav, 44);
    list[4] = 40;
    list[5] = 0;
    memcpy(list + 36, "LIST\004\000\000\000wavl", 12);
    char *language = NULL;
    size_t length = 0;
    float probability = 0;
    check(zsr_detect_language_bytes_v1(model, list, sizeof list, &language, &length, &probability) == ZSR_UNSUPPORTED, "unsupported WAV list");
    check(zsr_detect_language_ex_v1(model, wav, sizeof wav, 0, 1, true, false, &language, &length, &probability) == ZSR_OK, "extended detection");
    zsr_string_free_v1(language, length);
    zsr_stream_t *stream = NULL;
    check(zsr_stream_new_v1(model, 500, &stream) == ZSR_OK && stream != NULL, "stream init");
    zsr_stream_diagnostics_t d = {0};
    check(zsr_stream_diagnostics_v1(stream,&d)!=ZSR_OK,"undersized diagnostics");
    d.size=sizeof d;
    const char *categories[] = {"phone","card","ssn","dob","email","card","ip"};
    const uint32_t flags[] = {ZSR_SPOKEN_DIGITS,ZSR_CARD_CODES,ZSR_PARTIAL_SSN,ZSR_BIRTH_CUES_ONLY,
                             ZSR_INTERNAL_MAILBOXES,ZSR_PARTIAL_CARD,ZSR_PRESERVE_QUANTITIES};
    for (size_t i=0;i<sizeof flags/sizeof *flags;i++) {
        check(zsr_stream_configure_v1(stream, categories[i], false, .0001f)==ZSR_OK,"configure category");
        check(zsr_stream_redaction_flags_v1(stream,flags[i])==ZSR_OK,"stream modifier");
        check(zsr_stream_diagnostics_v1(stream,&d)==ZSR_OK && d.mask_flags==flags[i],"flag snapshot");
        check(zsr_stream_configure_v1(stream,"not-a-category",false,.0001f)!=ZSR_OK,"invalid configuration");
        check(zsr_stream_diagnostics_v1(stream,&d)==ZSR_OK && d.mask_flags==flags[i],"failed configuration preserves flags");
        check(zsr_stream_configure_v1(stream,"url",false,.0001f)==ZSR_OK,"replace categories");
        check(zsr_stream_redaction_flags_v1(stream,flags[i])!=ZSR_OK,"reject unrelated modifier");
        check(zsr_stream_diagnostics_v1(stream,&d)==ZSR_OK && d.mask_flags==0,"clear flags atomically");
    }
    check(zsr_stream_configure_v1(stream,"",false,.0001f)==ZSR_OK,"clear masks");
    uint32_t reason_code = UINT32_MAX;
    check(!zsr_stream_update_try_reason_v1(NULL,&reason_code) && reason_code==UINT32_MAX,"null update");
    check(zsr_stream_adaptive_endpoint_v1(stream, false) == ZSR_OK, "fixed endpoint");
    check(zsr_effective_threads_v1() >= 1, "effective concurrency");
    check(zsr_detect_language_ex_v1(model, wav, sizeof wav, 0, 1, false, false, NULL, NULL, NULL) != ZSR_OK, "required detection outputs");

    zsr_stream_update_v1 *upd = NULL;
    int16_t stereo[8] = {0};
    check(!zsr_stream_pending_v1(stream) && zsr_stream_silence_ms_v1(stream)>0, "initial endpoint");
    check(zsr_stream_push_pcm_s16le_v1(stream,stereo,1,16000,6,&upd)==ZSR_OK, "partial frame");
    check(zsr_stream_adaptive_endpoint_v1(stream,true)!=ZSR_OK && strcmp(zsr_last_error_v1(),"StreamStarted")==0,"partial frame freezes settings");
    check(zsr_stream_diagnostics_v1(stream,&d)==ZSR_OK && d.stage==ZSR_PENDING_FRAME &&
          d.remaining_frame_samples==zsr_stream_frame_remaining_v1(stream) &&
          d.pending==zsr_stream_pending_v1(stream) && d.effective_ms==zsr_stream_silence_ms_v1(stream),"coherent snapshot");
    check(zsr_stream_frame_remaining_v1(stream)==5 && zsr_stream_pending_v1(stream), "remaining channels");
    check(zsr_stream_update_try_reason_v1(upd,&reason_code) && reason_code==ZSR_BUFFERING,"checked update reason");
    check(zsr_stream_update_reason_v1(upd)==ZSR_BUFFERING && !zsr_stream_update_start_ms_v1(upd), "empty update metadata");
    zsr_stream_update_free_v1(upd);
    zsr_stream_reset_v1(stream);
    check(zsr_stream_push_pcm_f32_v1(stream,pcm,0,&upd)==ZSR_OK && upd->audio_cursor_ms==0,"empty float push");
    zsr_stream_update_free_v1(upd);
    check(zsr_stream_push_pcm_s16le_v1(stream,stereo,8,48000,2,&upd)==ZSR_OK,"stereo after empty float");
    zsr_stream_update_free_v1(upd);
    zsr_stream_reset_v1(stream);
    check(zsr_stream_push_pcm_s16le_v1(stream,stereo,0,48000,2,&upd)==ZSR_OK,"empty stereo push");
    zsr_stream_update_free_v1(upd);
    check(zsr_stream_push_pcm_f32_v1(stream, pcm, 4000, &upd) == ZSR_OK && upd != NULL, "stream push");
    check(upd->audio_cursor_ms == 250, "stream cursor");
    check(zsr_stream_lock_language_v1(stream,true)!=ZSR_OK && strcmp(zsr_last_error_v1(),"StreamStarted")==0,"settings frozen");
    zsr_stream_update_free_v1(upd);

    upd = NULL;
    check(zsr_stream_flush_v1(stream, &upd) == ZSR_OK && upd != NULL, "stream flush");
    zsr_stream_update_free_v1(upd);
    zsr_stream_free_v1(stream);

    zsr_model_free_v1(model);
    return 0;
}
