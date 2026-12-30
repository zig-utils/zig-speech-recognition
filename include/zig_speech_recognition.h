#ifndef ZIG_SPEECH_RECOGNITION_H
#define ZIG_SPEECH_RECOGNITION_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum zsr_status_t {
    ZSR_OK = 0,
    ZSR_INVALID_ARGUMENT = 1,
    ZSR_IO_ERROR = 2,
    ZSR_INVALID_AUDIO = 3,
    ZSR_INVALID_MODEL = 4,
    ZSR_OUT_OF_MEMORY = 5,
    ZSR_UNSUPPORTED = 6,
    ZSR_CANCELLED = 7,
    ZSR_RECOGNITION_FAILED = 8 /* Includes RedactionLimitExceeded. No partial masked result. */
} zsr_status_t;

typedef struct zsr_model zsr_model_t;
typedef struct zsr_stream zsr_stream_t;

typedef struct zsr_transcribe_options_v1 {
    uint32_t size; /* Set to sizeof(zsr_transcribe_options_v1). Smaller options are rejected. */
    uint8_t task;                 /* 0 = transcribe, 1 = translate */
    uint8_t beam_size;            /* 1 = greedy, >1 = beam search */
    uint8_t use_vad;              /* 1 = pause-aware VAD chunking */
    uint8_t dynamic_audio_ctx;    /* 1 = encode speech plus 2 s: at least 3 s on English-only models, at least 8 s on 12+ layer multilingual decoders, others use 30 s */
    uint8_t word_timestamps;      /* 1 = cross-attention DTW word timestamps */
    uint8_t diarize;              /* 1 = acoustic speaker diarization */
    uint8_t temperature_fallback; /* 1 = Whisper temperature fallback */
    uint8_t without_timestamps;   /* 1 = omit timestamp tokens */
    float temperature;
    uint32_t threads;
    const char *language;         /* NULL for auto-detect, a code, name or BCP-47 tag ("en", "fil-PH", "ceb"), or a candidate list ("tl,en") */
    const char *prompt;           /* Optional initial prompt */
    const char *hotwords;         /* Comma-separated hotwords to boost */
    const char *redact;           /* Comma-separated PII categories: email,phone,ssn,card,ip,url,dob or all */
    const zsr_model_t *draft_model; /* Optional draft model for lossless speculative decoding */
    uint32_t speakers;            /* Optional fixed speaker count (0 = auto; >0 implies diarize) */
    uint32_t best_of;             /* Candidate samples when temperature > 0 (0 or 1 = single) */
    float repetition_penalty;     /* Recent token repetition penalty (0 or 1.0 = off, e.g. 1.1) */
    uint8_t highpass;             /* 1 = apply 80 Hz high-pass filter before ASR */
    uint8_t normalize;            /* 1 = normalize quiet audio loudness to -20 dBFS RMS */
    uint8_t no_condition_on_prev; /* 1 = disable previous-chunk prompt conditioning */
    uint8_t _pad0;
    float patience;               /* Beam search patience factor (0 or 1.0 = default) */
    float hotword_boost;          /* Logit boost for hotword continuations (0 = default 2.5) */
    uint32_t vad_min_silence_ms;  /* VAD turn-split silence duration in ms (0 = default 400) */
    uint32_t vad_speech_pad_ms;   /* VAD padding around speech spans in ms (0 = default 200) */
} zsr_transcribe_options_v1;

/* Optional extension. Initialize base with zsr_default_options_v1(), set
 * base.size to sizeof(zsr_extended_options_v1), and pass &options.base.
 * Mode 0 supplies both representations, 1 only JSON, 2 only native fields.
 * Native mode can still render verbose_json on demand through result_format. */
typedef struct zsr_extended_options_v1 {
    zsr_transcribe_options_v1 base;
    uint64_t seed;
    uint32_t result_mode;
    uint32_t track_id; /* zero selects the first supported track */
} zsr_extended_options_v1;

/* All output slots are cleared before argument validation. To pass an
 * explicit zero, zero-initialize this extension and set extended.base.size
 * to sizeof(zsr_present_options_v1). Older layouts keep zero as the default. */
/* ZSR_STRICT_GREEDY requires beam_size 0 or 1. */
enum { ZSR_HAS_HOTWORD_BOOST=1, ZSR_HAS_VAD_MIN_SILENCE=2, ZSR_HAS_VAD_SPEECH_PAD=4, ZSR_STRICT_GREEDY=8 };
typedef struct zsr_present_options_v1 {
    zsr_extended_options_v1 extended;
    uint32_t present;
    uint32_t reserved;
} zsr_present_options_v1;

/* Zero initialize, initialize base.extended.base with zsr_default_options_v1(),
 * then set its size to sizeof(zsr_quality_options_v1). Thresholds are read
 * only with the corresponding HAS flag. */
enum {
    ZSR_SPOKEN_DIGITS = 1, ZSR_CARD_CODES = 2, ZSR_GROUP_REDACTIONS = 4,
    ZSR_STRICT_WAVE = 8, ZSR_HAS_NO_SPEECH = 16, ZSR_HAS_COMPRESSION = 32,
    ZSR_HAS_LOGPROB = 64, ZSR_PARTIAL_SSN = 128, ZSR_BIRTH_CUES_ONLY = 256,
    ZSR_INTERNAL_MAILBOXES = 512, ZSR_PARTIAL_CARD = 1024, ZSR_PRESERVE_QUANTITIES = 2048
};
typedef struct zsr_quality_options_v1 {
    zsr_present_options_v1 base;
    uint32_t flags;
    float no_speech_threshold, compression_ratio_threshold, logprob_threshold;
} zsr_quality_options_v1;

typedef struct zsr_word_v1 {
    const char *text;
    size_t text_len;
    uint32_t start_ms;
    uint32_t end_ms;
    float probability;
} zsr_word_v1;

typedef struct zsr_segment_v1 {
    uint32_t id;
    uint32_t start_ms;
    uint32_t end_ms;
    int32_t speaker;              /* -1 if unassigned, else >= 0 */
    float avg_logprob;
    float no_speech_prob;
    const char *text;
    size_t text_len;
    const zsr_word_v1 *words;
    size_t word_count;
} zsr_segment_v1;

typedef struct zsr_result_v1 {
    const char *text;
    size_t text_len;
    const char *language;
    size_t language_len;
    const char *json;
    size_t json_len;
    float language_prob;
    uint32_t duration_ms;
    uint32_t processing_ms;
    float rtf;
    const zsr_segment_v1 *segments;
    size_t segment_count;
} zsr_result_v1;

typedef struct zsr_stream_update_v1 {
    /* Append verbatim, including any leading separator. */
    const char *confirmed_text;
    size_t confirmed_len;
    const char *tentative_text;
    size_t tentative_len;
    uint32_t audio_cursor_ms;
} zsr_stream_update_v1;

/* Version (major * 10000 + minor * 100 + patch) and thread-local error text. */
uint32_t zsr_version_v1(void);
uint32_t zsr_max_threads_v1(void);
/* Build-dependent ceiling for parallel compute. */
uint32_t zsr_effective_threads_v1(void);
const char *zsr_last_error_v1(void);
zsr_transcribe_options_v1 zsr_default_options_v1(void);

/* Model lifecycle (GGML .bin, GGUF .gguf, HuggingFace .safetensors, + LoRA adapters). */
zsr_status_t zsr_model_load_file_v1(const char *path, size_t path_len, zsr_model_t **out_model);
zsr_status_t zsr_model_load_bytes_v1(const uint8_t *data, size_t data_len, const char *hint, size_t hint_len, zsr_model_t **out_model);
/* Pass vocab.json bytes alongside a Whisper Safetensors checkpoint. */
zsr_status_t zsr_model_load_bytes_with_vocab_v1(const uint8_t *data, size_t data_len, const char *hint, size_t hint_len, const uint8_t *vocab, size_t vocab_len, zsr_model_t **out_model);
zsr_status_t zsr_model_new_synthetic_v1(zsr_model_t **out_model);
zsr_status_t zsr_model_attach_lora_file_v1(zsr_model_t *model, const char *path, size_t path_len, uint32_t *out_attached);
zsr_status_t zsr_model_info_v1(const zsr_model_t *model, char **out_json, size_t *out_len);
/* Quantize and save model to GGML (.bin/.ggml) or 32-byte-aligned GGUF v3 (.gguf). */
zsr_status_t zsr_model_save_v1(const zsr_model_t *model, const char *path, size_t path_len, const char *qtype, size_t qtype_len);
void zsr_model_free_v1(zsr_model_t *model);

/* Offline transcription, format rendering & language detection (any format decoded by zig-audio or raw PCM). */
zsr_status_t zsr_transcribe_file_v1(const zsr_model_t *model, const char *path, size_t path_len, const zsr_transcribe_options_v1 *opts, zsr_result_v1 **out_result);
/* Synchronous callbacks, borrowed bytes valid only for that callback.
 * Return the number of bytes filled, zero for EOF or UINT32_MAX to cancel.
 * A non-null segment callback receives one JSON object at a time, returns
 * false to cancel, and leaves only summary metadata in the final result. */
typedef uint32_t (*zsr_read_fn_v1)(void *, uint8_t *, uint32_t);
typedef bool (*zsr_emit_fn_v1)(void *, const char *, size_t);
zsr_status_t zsr_transcribe_reader_v1(zsr_model_t *model, void *ctx, zsr_read_fn_v1 read_fn, zsr_emit_fn_v1 emit_fn, const zsr_transcribe_options_v1 *opts, zsr_result_v1 **out_result);
zsr_status_t zsr_transcribe_bytes_v1(const zsr_model_t *model, const uint8_t *data, size_t data_len, const zsr_transcribe_options_v1 *opts, zsr_result_v1 **out_result);
/* Prepare recognition options and tokenize prompts and hotwords without inference. */
zsr_status_t zsr_validate_options_v1(const zsr_model_t *model, const zsr_transcribe_options_v1 *opts);
zsr_status_t zsr_transcribe_pcm_f32_v1(const zsr_model_t *model, const float *samples, size_t sample_count, uint32_t sample_rate, uint8_t channels, const zsr_transcribe_options_v1 *opts, zsr_result_v1 **out_result);
zsr_status_t zsr_transcribe_pcm_s16le_v1(const zsr_model_t *model, const int16_t *samples, size_t sample_count, uint32_t sample_rate, uint8_t channels, const zsr_transcribe_options_v1 *opts, zsr_result_v1 **out_result);
/* Caption width 0 selects 42. Cue count 0 disables splitting. Numeric limits
 * are 4096. A nonzero word cap requires usable word timings and fails with
 * MissingWordTimings or IndivisibleWordTiming when it cannot be met. */
#define ZSR_NO_WRAP UINT32_MAX
/* On success release every non-null output with zsr_string_free_v1,
 * even when out_len is zero (for example, silent SRT or JSONL). */
zsr_status_t zsr_result_format_v1(const zsr_result_v1 *result, const char *format, size_t format_len, uint32_t max_line_width, uint32_t max_words_per_cue, char **out_text, size_t *out_len);
/* Track zero selects the default. Use zsr_string_free_v1 on success. */
zsr_status_t zsr_detect_language_ex_v1(const zsr_model_t *model, const uint8_t *data, size_t data_len, uint32_t track, uint32_t threads, bool highpass, bool normalize, char **out_lang, size_t *out_lang_len, float *out_prob);
enum { ZSR_SCAN_SPEECH=1, ZSR_SCAN_SILENCE=2, ZSR_SCAN_LIMIT=3 };
/* Both scan outputs are optional and cleared on failure. */
zsr_status_t zsr_detect_language_scan_v1(const zsr_model_t *model, const uint8_t *data, size_t data_len, uint32_t track, uint32_t threads, bool highpass, bool normalize, char **out_lang, size_t *out_lang_len, float *out_prob, uint64_t *scanned_ms, uint32_t *reason);
zsr_status_t zsr_detect_language_bytes_v1(const zsr_model_t *model, const uint8_t *data, size_t data_len, char **out_lang, size_t *out_lang_len, float *out_prob);
/* Zero-based index across segments. Missing words also return true. */
bool zsr_word_approximate_v1(const zsr_result_v1 *result, size_t index);
/* Includes segments delivered to a callback and omitted from the retained array. */
size_t zsr_result_delivered_count_v1(const zsr_result_v1 *result);
void zsr_result_free_v1(zsr_result_v1 *result);

/* Real-time LocalAgreement-N streaming sessions (16 kHz mono float32 PCM chunks).
 * step_ms is 1..24000 (0 selects 1000), agreement_n is 2..8 (0 selects 2).
 * Each successful stream creation retains its model until stream_free.
 * The caller can release its own reference before the last stream ends.
 * Serialize access to each stream and do not mutate an active model. */
/* CLI-compatible steps are 200..24000 ms within model context. Shorter
 * steps increase decoding work. Silence 0 disables commits. Positive
 * intervals below 125 ms use 125 ms. The simple constructor enables adaptive pauses.
 * The extended constructor uses fixed silence intervals. Override the policy before the first push. */
zsr_status_t zsr_stream_adaptive_endpoint_v1(zsr_stream_t *stream, bool enabled);
zsr_status_t zsr_stream_new_v1(const zsr_model_t *model, uint32_t step_ms, zsr_stream_t **out_stream);
zsr_status_t zsr_stream_new_ex_v1(
    const zsr_model_t *model,
    uint32_t step_ms,
    uint32_t agreement_n,
    uint32_t silence_commit_ms,
    uint32_t threads,
    const char *language,
    zsr_stream_t **out_stream
);
/* Rate and channel count are fixed until flush. F32 and S16 may alternate at 16 kHz mono on complete frames. */
/* Configure before input. Redaction is a comma-separated category list.
 * After a failed partial push, reset before continuing with a new recording. */
zsr_status_t zsr_stream_lock_language_v1(zsr_stream_t *stream, bool enabled);
zsr_status_t zsr_stream_configure_v1(zsr_stream_t *stream, const char *redact, bool changes_only, float silence_rms_threshold);
/* Configure resets all modifiers, including on repeated calls. Apply flags
 * after each configure and before audio. Valid combinations include
 * ZSR_SPOKEN_DIGITS with a numeric category, ZSR_CARD_CODES and
 * ZSR_PARTIAL_CARD with card, ZSR_PARTIAL_SSN with ssn, ZSR_BIRTH_CUES_ONLY
 * with dob, ZSR_INTERNAL_MAILBOXES with email, and ZSR_PRESERVE_QUANTITIES
 * with phone or ip. A successful call replaces all earlier flags. */
zsr_status_t zsr_stream_redaction_flags_v1(zsr_stream_t *stream, uint32_t flags);
void zsr_stream_reset_v1(zsr_stream_t *stream);
/* Field offsets in declaration order, omitting padding, reserved and embedded
 * struct fields. Then the sizes of base, extended, present and quality options.
 * Returns required count. Writes only if capacity suffices. */
size_t zsr_options_layout_v1(uint32_t *dst, size_t capacity);
enum { ZSR_AGREEMENT, ZSR_ADAPTIVE_PAUSE, ZSR_SILENCE, ZSR_WINDOW, ZSR_FLUSH, ZSR_BUFFERING };
/* Pass a live update. A null pointer returns zero for compatibility.
 * Use the checked wrapper below to distinguish missing updates. */
uint32_t zsr_stream_update_reason_v1(const zsr_stream_update_v1 *update);
static inline bool zsr_stream_update_try_reason_v1(const zsr_stream_update_v1 *update, uint32_t *reason) {
    if (!update || !reason) return false;
    *reason = zsr_stream_update_reason_v1(update);
    return true;
}
uint64_t zsr_stream_update_start_ms_v1(const zsr_stream_update_v1 *update);
/* Set size to sizeof *out. Read between calls on the owning thread.
 * Configure replaces categories and resets mask_flags. Set flags afterwards.
 * Frozen settings return invalid argument with the StreamStarted diagnostic.
 * Flush and reset increment generation. Stage 4 withholds private text. */
enum { ZSR_PENDING_NONE, ZSR_PENDING_FRAME, ZSR_PENDING_RESAMPLER, ZSR_PENDING_RECOGNIZER, ZSR_PENDING_REDACTION };
typedef struct {
    uint32_t size, generation, requested_ms, effective_ms, mask_flags;
    uint32_t remaining_frame_samples, pending, stage, source_frames, recognizer_samples;
} zsr_stream_diagnostics_t;
zsr_status_t zsr_stream_diagnostics_v1(const zsr_stream_t *stream, zsr_stream_diagnostics_t *out);
uint32_t zsr_stream_frame_remaining_v1(const zsr_stream_t *stream);
uint32_t zsr_stream_silence_ms_v1(const zsr_stream_t *stream);
bool zsr_stream_pending_v1(const zsr_stream_t *stream);
/* audio_cursor_ms saturates at UINT32_MAX. This accessor retains the full clock. */
uint64_t zsr_stream_update_time_ms_v1(const zsr_stream_update_v1 *update);
bool zsr_stream_update_changed_v1(const zsr_stream_update_v1 *update);
/* A zero count with a valid pointer leaves the format and cursor unchanged. */
zsr_status_t zsr_stream_push_pcm_f32_v1(zsr_stream_t *stream, const float *samples_16k, size_t sample_count, zsr_stream_update_v1 **out_update);
zsr_status_t zsr_stream_push_pcm_s16le_v1(zsr_stream_t *stream, const int16_t *samples, size_t sample_count, uint32_t sample_rate, uint8_t channels, zsr_stream_update_v1 **out_update);
zsr_status_t zsr_stream_flush_v1(zsr_stream_t *stream, zsr_stream_update_v1 **out_update);
void zsr_stream_update_free_v1(zsr_stream_update_v1 *update);
void zsr_stream_free_v1(zsr_stream_t *stream);

/* Free strings returned by zsr_model_info_v1 / zsr_detect_language_bytes_v1. */
void zsr_string_free_v1(char *ptr, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* ZIG_SPEECH_RECOGNITION_H */
