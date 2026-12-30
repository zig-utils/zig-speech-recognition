#include <zig_speech_recognition.h>
#include <stdio.h>
#include <string.h>
int main(void) {
    zsr_model_t *model = NULL;
    if (zsr_model_new_synthetic_v1(&model)) return 1;
    float samples[6400] = {0};
    for (int mode = 0; mode <= 2; mode++) {
        zsr_extended_options_v1 o = {0};
        o.base = zsr_default_options_v1();
        o.base.size = sizeof o;
        o.result_mode = mode;
        zsr_result_v1 *r = NULL;
        if (zsr_transcribe_pcm_f32_v1(model, samples, 6400, 16000, 1, &o.base, &r)) return 2;
        const char *names[] = {"txt","json","verbose_json","csv","srt","jsonl","lrc"};
        for (int i = 0; i < 7; ++i) {
            for (int n = 0; n <= 1; ++n) {
                char *p = NULL;
                size_t len = 0;
                int status = zsr_result_format_v1(r,names[i],strlen(names[i]),42,n,&p,&len);
                printf("%d %s %d status=%d ptr=%d bytes=%zu\n",mode,names[i],n,status,p!=NULL,len);
                if (p) zsr_string_free_v1(p,len);
            }
        }
        zsr_result_free_v1(r);
    }
    zsr_model_free_v1(model);
    return 0;
}
