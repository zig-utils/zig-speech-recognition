"""Independent broad phonetic boundaries, measured before reading alignments.
Plot 0–7500 Hz with ffmpeg showspectrumpic=s=900x230:legend=1:scale=log:color=intensity:stop=7500.
Hand estimates use onset of voicing, stop closures, frication and formant changes.
Allow 30–50 ms ambiguity, especially for the joined three/one transition.
"""
import sys,json
from experiments import check,say,digest
cases=[
('Samantha',175,'25a9e0cd8b71316484214fae6695448dcd403bc952b8da31bdcb37808f8a1bbb',
 [[10,300],[302,542],[546,790],[790,1055],[1058,1300],[1308,1714]]),
('Daniel',220,'6e4d40aeed2bbbdcfd3be435344e6fcb6be41264f50c4b09621575716b854990',
 [[14,213],[220,405],[422,650],[655,858],[860,1045],[1072,1468]])]
for v,rate,key,spans in cases:
    target='One two three one two three.'
    a=say(v,target,rate)
    if digest(a)!=key:sys.exit('Different synthesis. Relabel the waveform before measuring boundaries.')
    check('boundaries',v,target,a,rate=rate,labels_ms=spans)
