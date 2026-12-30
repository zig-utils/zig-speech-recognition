from pathlib import Path
p=Path("review/fix3/chaincompare.py")
s=p.read_text().replace("expected=array.array('f')","expected=bytearray()").replace("expected.extend(read(q))","expected.extend(sp.check_output(['ffmpeg','-v','error','-i',p,'-f','f32le','-']))").replace("x=read(combined)","""x=read(combined)
        sp.run(['ffmpeg','-v','error','-y','-f','f32le','-ar','48000','-ac','2','-i','-','-c:a','pcm_f32le',q],input=expected,check=True)
        expected=read(q)""")
p.with_name("chainpcm.py").write_text(s)
