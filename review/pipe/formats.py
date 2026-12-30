from pathlib import Path
import subprocess as sp,json
base=['zig-out/bin/asr','transcribe','-m','review/pipe/model.bin','-t','1','--no-vad','-f','verbose_json']
def program(args,**kw):
 proc=sp.run(args,timeout=25,stdout=sp.PIPE,stderr=sp.PIPE,**kw)
 if proc.returncode!=0:raise Exception(args,proc.returncode,proc.stderr[:240])
 return proc.stdout
dir=Path('review/pipe')
audio=Path('../zig-audio/src/fixtures')
for name in ['tone.flac','tone.aac','tone.opus','tone.ogg','tone.mp3','tone.webm','tone.m4a','tone.alac.m4a','tone.pcm.mov','tone.fragmented.m4a','tone.aiff','tone.fast.m4a']:
 path=audio/name
 if name in ['tone.aiff','tone.fast.m4a']:
  path=dir/name
  options=['-c:a','copy','-movflags','faststart'] if name.endswith('m4a') else ['-c:a','pcm_s16be']
  program(['ffmpeg','-y','-loglevel','error','-i',str(audio/'tone.m4a')]+options+[str(path)])
 file=json.loads(program(base+[str(path)]))
 with path.open('rb') as f:
  redir=json.loads(program(base+['-'],stdin=f))
 assert redir['segments']==file['segments'] and redir['duration']==file['duration']
 if name in ['tone.m4a','tone.alac.m4a','tone.pcm.mov']:
  failed=sp.run(base+['-'],input=path.read_bytes(),capture_output=True,timeout=25)
  assert failed.returncode and b'backward seek' in failed.stderr
  print(name,'OK seekable, rejected on pipe',flush=True)
  continue
 pipe=json.loads(program(base+['-'],input=path.read_bytes()))
 assert pipe['segments']==file['segments'] and pipe['duration']==file['duration']
 print(name,'OK pipe and seekable',file['duration'],flush=True)
