from pathlib import Path
import struct
p=Path('src/codecs/aac_decoder.zig')
def box(name,data):return struct.pack('>I4s',8+len(data),name)+data
def traf(t,flags,offset,n):
 return box(b'traf',box(b'tfhd',struct.pack('>IIII',flags,t,1024,n))+box(b'trun',struct.pack('>II',int(offset!=None),1)+(struct.pack('>i',offset) if offset!=None else b'')))
moof=box(b'moof',traf(2,0x20018,128,3)+traf(1,24,None,2))
payload=moof+box(b'mdat',b'xyzuv')
payload=payload.replace(struct.pack('>I',128),struct.pack('>I',len(moof)+8))
s=p.read_text()+'''
test "implicit second traf starts at the end of the preceding track" {
    const bytes="'''+''.join('\\x%02x'%x for x in payload)+'''";
    var input=std.Io.Reader.fixed(bytes);
    const a=std.testing.allocator;
    var stream=Mp4Stream{.a=a,.input=&input};
    defer stream.packet.deinit(a);
    defer stream.fragment.deinit(a);
    try std.testing.expectEqualSlices(u8,"uv",(try stream.fragmentPacket(1)).?);
}
'''
p.write_text(s)
p=Path('README.md')
s=p.read_text().replace('Individual Ogg packets, MP4 indexes and MP4 access units are limited\nto 16 MiB each.', '''Set `PcmSink.track_id` to select an MP4 or WebM track. By default
the first supported audio track is used. Seekable MP4 inputs page sample tables
from the source. Individual Ogg packets, retained forward-only MP4 indexes,
fragment headers and MP4 access units are limited to 16 MiB each.''')
p.write_text(s)
