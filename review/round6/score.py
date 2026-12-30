import os,json,subprocess
for line in """en|$0.50|fifty cents
en|$1.5|one dollar fifty
en|$1.05|one dollar and five cents
en|$1.50|one dollar and fifty cents
en|$1.005|$1.05
en|£0.01|one penny
en|€2.50|two euros fifty cents
en|£10|10 dollars
en|$10|ten pounds
en|$0|zero dollars
en|50¢|fifty cents
en|1.2 million|1200000
en|2.5 billion|2500000000
en|one hundred and five thousand|105000
en|one twenty three|123
en|twenty twenty four|2024
en|one hundred percent|100%
en|5%|5
en|5-10|510
en|5-10|5 10
en|-10|10
en|+10|10
en|−10|10
en|1/2|12
en|1:30|130
en|12:30|twelve thirty
en|$5 million|five million dollars
en|twenty-first|21st
en|21st|21
en|3.05|three point zero five
en|1.50|1.5
en|001|1
en|1,234.50|1234.50
en|1,23,456|123456
en|1,23|1 23
en|1234,567|1234567
en|it’s|it is
en|I'd|I would
en|he's|he is
en|John's car|John is car
en|we're|we are
en|they've|they have
en|y'all|you all
en|u.s.a.|usa
en|U.S.|us
en|U.S.|u s
en|[music] hello|hello
en|[hello] world|world
en|(hello) world|world
en|um uh|hello world
en|we…go|we go
en|café|café
en|foo/bar|foobar
en|R&D|R and D
fr|1,5|1.5
fr|1.500|1500
fr|1 234,56|1234,56
fr|1 234 567,89|1234567,89
fr|1234 567|1234567
fr|1 234 567|1234567
de|1.234,56|1234,56
de|1.5|15
es|1.500|1500
it|1.500|1500
pt-BR|1.500|1500
ar|١٢٣٫٤٥|123.45
hi|१२३|123
zh-Hant-TW|你好|你 好
zh_CN|你好|你 好
ja|東京。|東京
zh|ＡＢＣ|abc
th|ภาษา ไทย|ภาษาไทย
vi|má|ma
el|ΟΣ|ος
tr|İ|i
de|Straße|STRASSE
fr|école|ecole
en-US-extra|hi|hi
und|hello|hello
en-1234|hello|hello""".splitlines():
 l,x,y=line.split('|')
 p=subprocess.run([os.environ['ASR'],'eval','--ref',x,'--hyp',y,'--json','-l',l],capture_output=True,text=True)
 if p.returncode: print(line,'ERR',p.stderr[:90].strip());continue
 z=json.loads(p.stdout)
 print(line,'=' if z['exact_match'] else '!',z['ref_words'],z['primary_metric'],round(z['wer'],2),round(z['cer'],2))
