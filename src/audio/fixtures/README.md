These are synthetic stereo signals for the ingestion tests. FFmpeg 9.0.2 was used
to create the fixtures once. Running the tests requires only the Zig toolchain.

```sh
ffmpeg -f lavfi -i 'aevalsrc=0.25*sin(440*2*PI*t)|0.125*sin(660*2*PI*t):s=44100:d=0.45' -c:a libmp3lame stereo.mp3
ffmpeg -f lavfi -i 'aevalsrc=0.5*sgn(sin(25*2*PI*t))|0.25*sgn(sin(37.5*2*PI*t)):s=96000:d=2' -sample_fmt s16 -c:a flac -metadata_header_padding 0 pulse.flac
ffmpeg -f lavfi -i 'sine=frequency=440:sample_rate=16000:duration=0.5' -af 'apad=whole_dur=34' -c:a flac -metadata_header_padding 0 live.flac
ffmpeg -f lavfi -i 'aevalsrc=0.25*sin(440*2*PI*t)|0.125*sin(660*2*PI*t):s=48000:d=0.31' -c:a aac -strict experimental late.m4a
```
