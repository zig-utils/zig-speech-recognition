"""Boot a verified FreeBSD 14.4 amd64 boot-only ISO in a temporary, offline VM.
Usage: python3 review/round13/freebsd.py IMAGE.iso.xz BUILD_PREFIX
See README for the cross-compile steps. Requires bsdtar and qemu-system-x86_64.
"""
import hashlib, json, lzma, mmap, shutil, subprocess, sys, tarfile, tempfile, wave
from pathlib import Path

image,build=map(Path,sys.argv[1:])
digest='875d0782fcd0217f9ea03479a2a0d9315133607d090ac317645fe356ba6b770f'
with image.open('rb') as f:
    if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
        raise SystemExit('Unexpected image SHA-256')
rc=b"""#!/bin/sh
exec >/dev/console 2>&1
PATH=/sbin:/bin:/usr/sbin:/usr/bin:/rescue
export PATH
echo START_GUEST
uname -a
run_tests() {
    mount -t tmpfs -o size=140m tmpfs /tmp || return 1
    cd /tmp || return 1
    export LD_LIBRARY_PATH=/tmp:/lib:/usr/lib
    tar -xf /dev/vtbd0 &&
    ./asr version &&
    ./asr transcribe -m fixture.bin -t 1 --json silence.wav &&
    ./smoke && echo PASSED_C_SMOKE
}
run_tests
echo END_GUEST
halt -p
"""
with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp)
    iso=d/'guest.iso'
    disk=d/'files.tar'
    with lzma.open(image) as src,iso.open('wb') as dst:
        shutil.copyfileobj(src,dst)
    # Only edit the guest boot configuration in the disposable ISO copy.
    def member(name):
        return subprocess.check_output([shutil.which('bsdtar') or 'tar','-xOf',iso,name])
    old=member('etc/rc')
    conf=member('boot/defaults/loader.conf')
    config=b'console="comconsole"\nboot_serial="YES"\nautoboot_delay="1"\nkern.cam.boot_delay="100"\n'
    with iso.open('r+b') as f,mmap.mmap(f.fileno(),0) as data:
        pos=data.find(old)
        assert pos>=0 and len(old)>len(rc)
        data[pos:pos+len(old)]=rc.ljust(len(old),b' ')
        pos=data.find(conf)
        end=conf.index(b'\n\n')+1
        assert pos>=0 and end>len(config) and all(line.startswith(b'#') for line in conf[:end].splitlines())
        data[pos:pos+end]=config.ljust(end,b' ')
    with wave.open(str(d/'silence.wav'),'wb') as wav:
        wav.setparams((1,2,16000,0,'NONE','NONE'))
        wav.writeframes(bytes(16000))
    payload={'asr':build/'bin/asr','libzig-speech-recognition.so':build/'lib/libzig-speech-recognition.so',
             'smoke':build/'smoke','fixture.bin':Path('zig-out/r9/synthetic.bin'),'silence.wav':d/'silence.wav'}
    with tarfile.open(disk,'w',format=tarfile.USTAR_FORMAT,dereference=True) as tar:
        for name,path in payload.items():
            tar.add(path,arcname=name)
    output=subprocess.check_output(['qemu-system-x86_64','-accel','tcg','-cpu','max','-smp','2','-m','640',
        '-nic','none','-boot','d','-cdrom',iso,'-drive',f'file={disk},format=raw,if=virtio,readonly=on',
        '-no-reboot','-display','none','-serial','stdio','-monitor','none'],timeout=180,stderr=subprocess.STDOUT)
    report=output.decode(errors='replace').replace('\r','').split('START_GUEST\n')[-1].split('END_GUEST')[0]
    if 'PASSED_C_SMOKE' not in report:
        raise RuntimeError(report[-1500:])
    result=json.loads(next(line for line in report.splitlines() if line.startswith('{')))
    assert result['text']=='' and result['duration']==0.5
    print(report.strip())
