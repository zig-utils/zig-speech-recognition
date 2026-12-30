#include "zig_speech_recognition.h"
#include <stdio.h>
#include <assert.h>
static uint32_t read_wave(void *ctx, uint8_t *bytes, uint32_t len) {
    return ctx ? (uint32_t)fread(bytes,1,len,(FILE*)ctx) : UINT32_MAX;
}
static bool observe(void *ctx, const char *line, size_t size) {
    printf("got %zu bytes\n",size);
    return true;
}
int main(void) {
    zsr_model_t *model = NULL;
    assert(!zsr_model_new_synthetic_v1(&model));
    zsr_extended_options_v1 opt = {.base=zsr_default_options_v1()};
    opt.base.size=sizeof opt;
    opt.base.use_vad=0;
    zsr_result_v1 *result=NULL;
    int code=zsr_transcribe_reader_v1(model,NULL,read_wave,observe,&opt.base,&result);
    printf("UINT32_MAX read status %d, expected %d, error %s\n",code,ZSR_CANCELLED,zsr_last_error_v1());
    for (int mode=0;mode<=2;mode++) {
        opt.result_mode=mode;
        FILE *f=fopen("review/ms/ref.wav","rb");
        assert(f);
        code=zsr_transcribe_reader_v1(model,f,read_wave,observe,&opt.base,&result);
        fclose(f);
        if (code) {printf("%d %s\n",code,zsr_last_error_v1());continue;}
        char *out=NULL;
        size_t len=0;
        code=zsr_result_format_v1(result,"verbose_json",12,0,0,&out,&len);
        printf("mode %d delivered %zu status %d %.*s\n",mode,zsr_result_delivered_count_v1(result),code,(int)len,out?out:"");
        if(out)zsr_string_free_v1(out,len);
        zsr_result_free_v1(result);
    }
    zsr_model_free_v1(model);
    return 0;
}
