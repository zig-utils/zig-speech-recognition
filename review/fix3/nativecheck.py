from pathlib import Path
p=Path('tests/c/smoke.c')
s=p.read_text().replace('    zsr_stream_t *stream = NULL;', '''    zsr_extended_options_v1 extended = {0};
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

    zsr_stream_t *stream = NULL;''')
p.write_text(s)
