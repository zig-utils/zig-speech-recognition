set -e
cd review/compressed
for pair in flac:flac mp3:libmp3lame opus:libopus webm:libopus ogg:vorbis aac:aac m4a:aac alac.m4a:alac pcm.mov:pcm_s16le; do
 ffmpeg -v error -y -f lavfi -i 'aevalsrc=0.25*sin(440*2*PI*t)|0.125*sin(660*2*PI*t):s=48000:d=0.31' -c:a ${pair#*:} -strict experimental tone.${pair%%:*}
done
ffmpeg -v error -y -f lavfi -i 'aevalsrc=0.25*sin(440*2*PI*t)|0.125*sin(660*2*PI*t):s=48000:d=120' -c:a flac long.flac
