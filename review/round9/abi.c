#include <zig_speech_recognition.h>
#include <stdio.h>
#include <string.h>
int main(int argc, char **argv) {
    zsr_model_t *m = NULL;
    if (argc != 2 || zsr_model_load_file_v1(argv[1],strlen(argv[1]),&m)) return 1;
    int16_t pcm[160000];
    FILE *input=fopen("review/ms/ref.pcm","rb");
    if (!input) return 2;
    size_t n=fread(pcm,sizeof *pcm,160000,input);
    fclose(input);
    for(int i=0;i<15;i++){
        zsr_present_options_v1 o={0};
        zsr_transcribe_options_v1 *v=&o.extended.base;
        *v=zsr_default_options_v1();
        v->size=sizeof o;
        const char *names[]={"defaults","empty language","whitespace auto","explicit boost 0","positive boost","redact comma","redact empty","language mixed","blank prompt","two beams best of two","vad false","greedy and beam","padding present","empty hotwords","empty hotword element"};
        switch(i){
          case 1:v->language="";break;
          case 2:v->language=" auto ";break;
          case 3:o.present=ZSR_HAS_HOTWORD_BOOST;v->hotword_boost=0;break;
          case 4:v->hotword_boost=12;break;
          case 5:v->redact="phone,";break;
          case 6:v->redact="";break;
          case 7:v->language="eN_gB";break;
          case 8:v->prompt="  ";break;
          case 9:v->beam_size=2;v->best_of=2;break;
          case 10:v->use_vad=0;break;
          case 11:v->beam_size=2;o.present=ZSR_STRICT_GREEDY;break;
          case 12:v->use_vad=0;o.present=ZSR_HAS_VAD_SPEECH_PAD;break;
          case 13:v->hotwords="";break;
          case 14:v->hotwords="hello,,world";break;
        }
        int rc=zsr_validate_options_v1(m,v);
        printf("%s %d %s\n",names[i],rc,zsr_last_error_v1());
    }
    for(int words=0; words<2; ++words){
        zsr_transcribe_options_v1 o=zsr_default_options_v1();
        o.word_timestamps=words;
        zsr_result_v1 *r=NULL;
        if(zsr_transcribe_pcm_s16le_v1(m,pcm,n,16000,1,&o,&r))return 3;
        const char *names[]={"srt","vtt","html","ass","tsv_speakers","json"};
        for (int k=0;k<6;k++)for(int j=0;j<4;j++){
            char *p=NULL;size_t size=0;
            int rc=zsr_result_format_v1(r,names[k],strlen(names[k]),j==0?0:j==1?42:j==2?90:42,j==3?1:0,&p,&size);
            printf("words=%d %s variant=%d code=%d bytes=%zu ",words,names[k],j,rc,size);
            if(p){for(size_t u=0;u<size && u<108;u++)putchar(p[u]=='\n'?'|':p[u]);zsr_string_free_v1(p,size);}
            puts("");
        }
        zsr_result_free_v1(r);
    }
    zsr_model_free_v1(m);
    return 0;
}
