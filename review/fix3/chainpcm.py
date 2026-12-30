from pathlib import Path
import array, subprocess as sp, math,tempfile
d=Path('review/fix3')
def cos(x,y):
    return sum(a*b for a,b in zip(x,y))/math.sqrt(sum(a*a for a in x)*sum(b*b for b in y))
def read(p):
    return array.array('f',sp.check_output([d/'ingress',p]))
def ff(*args):
    sp.check_call(['ffmpeg','-nostdin','-v','error','-y',*map(str,args)])
with tempfile.TemporaryDirectory(dir=d) as tmp:
    root=Path(tmp)
    for ext,codec in [('ogg','vorbis'),('opus','libopus')]:
        segments=[]
        expected=bytearray()
        for i in range(2):
            p=root/f'link{i}.{ext}'
            ff('-f','s16le','-ar',16000,'-ac',1,'-i','review/ms/ref.pcm','-ar',48000,'-ac',2,'-c:a',codec,'-strict','experimental',p)
            q=root/f'link{i}.wav'
            ff('-i',p,'-c:a','pcm_f32le',q)
            expected.extend(sp.check_output(['ffmpeg','-v','error','-i',p,'-f','f32le','-']))
            segments.append(p.read_bytes())
        combined=root/f'joined.{ext}'
        combined.write_bytes(b''.join(segments))
        x=read(combined)
        sp.run(['ffmpeg','-v','error','-y','-f','f32le','-ar','48000','-ac','2','-i','-','-c:a','pcm_f32le',q],input=expected,check=True)
        expected=read(q)
        print(ext,len(x),len(expected),cos(x,expected))
        assert len(x)==len(expected) and cos(x,expected)>.9999
    p=Path('../zig-audio/src/fixtures/tone.ogg')
    q=root/'tone.wav'
    sp.check_call([d/'sf/bin/python','-c','import soundfile as sf,sys; f=sf.SoundFile(sys.argv[1]); x=f.buffer_read(-1,dtype="float32"); print("libsndfile",len(f),f.samplerate,flush=True); o=sf.SoundFile(sys.argv[2],"w",samplerate=f.samplerate,channels=f.channels,subtype="FLOAT"); o.buffer_write(x,dtype="float32"); o.close()',p,q])
    x=read(p)
    expected=read(q)
    print(p,len(x),len(expected),cos(x,expected))
    assert len(x)==len(expected) and cos(x,expected)>.9999
