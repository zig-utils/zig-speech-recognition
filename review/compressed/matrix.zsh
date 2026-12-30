set -eu
cd review/compressed
mkdir -p more
for rate in 8000 16000 44100 48000; do
for ch in 1 2; do
for pair in flac:flac mp3:libmp3lame opus:libopus webm:libopus aac:aac m4a:aac alac.m4a:alac pcm.mov:pcm_s16le; do
 ffmpeg -v error -y -f lavfi -i "sine=frequency=510:sample_rate=$rate:duration=0.67" -ac $ch -c:a ${pair#*:} -strict experimental more/$rate-$ch.${pair%%:*}
done
done
done
./oldasr more/* 2>old-matrix
./newasr more/* 2>new-matrix
wc -l *-matrix
diff old-matrix new-matrix
