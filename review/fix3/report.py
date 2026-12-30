from pathlib import Path
import json,subprocess as sp,collections
d=Path('review/fix3')
items=json.loads((d/'progress.json').read_text())
repos=[('zig-speech-recognition','468a3e1',52197056684),('zig-audio','6a51317',52192938701),('zig-http','03fb6d9',52190079728)]
def git(name,*args):
    return sp.check_output(['git','-C','../'+name,*args],text=True).strip()
allcommits={}
lines=['# Speech recognition audit resolution','', 'The [ranked audit](../round3/README.md) covers three critical, 31 high, 63 medium and 23 lower-priority findings. Each row links to the changes that address it. Several findings share an implementation. The short Vorbis timing investigation confirmed the existing trim.','', '## Revisions and checks','', '| Repository | Main commit | Commits | GitHub Actions |','|---|---|---:|---|']
for repo,base,run in repos:
    full=git(repo,'rev-parse','HEAD')
    url='https://github.com/zig-utils/'+repo
    commits=git(repo,'log','--format=%H%x09%s%x09%an','%s..HEAD'%base).splitlines()
    for ci in commits:
        sha,title,author=ci.split('\t')
        assert author=='Chris'
        assert sha[:7] not in allcommits
        allcommits[sha[:7]]=(repo,title,url+'/commit/'+sha)
    status=json.loads(sp.check_output(['gh','api','repos/zig-utils/'+repo+'/actions/runs/'+str(run)],text=True))
    assert status['head_sha']==full
    jobs=json.loads(sp.check_output(['gh','api','repos/zig-utils/'+repo+'/actions/runs/'+str(run)+'/jobs?filter=latest&per_page=100'],text=True))['jobs']
    state=(status['conclusion'] or status['status'])+' · '+str(sum(j['conclusion']=='success' for j in jobs))+'/'+str(len(jobs))
    if status['conclusion']=='success':
        assert all(j['conclusion']=='success' for j in jobs)
    assert all(j['head_sha']==full for j in jobs)
    lines.append(f'| {repo} | [{full[:7]}]({url}/tree/{full}) | {len(commits)} | [{state}]({url}/actions/runs/{run}) |')
lines.extend(['','Speech pins both dependencies by full main revision and Zig content hash. No release or tag was created. The build graph now [uses the production module options for tests]('+allcommits['0225dc3'][2]+'). The [updated guide]('+allcommits['e1229ff'][2]+') explains streaming and the client contracts.','',
'## Verification highlights','',
'- [Input comparison](formatsfinal.log) checked all 24 cases through file, stdin and byte input. Every case returned byte-identical 16 kHz PCM across the three paths. The edited and regular AAC files now match the FFmpeg reference length with zero measured offset. The fragmented byte path also decodes.',
'- [ALAC](losslessfinal.log) matched all eight independent PCM references at 16 and 48 kHz, mono and stereo, across both sample formats. [Track selection](checktracks.log) returned 0.31 s and 0.65 s for different tracks, with file, memory and callback input agreeing.',
'- [Ogg verification](chainpcm.log) used FFmpeg on each link separately and then resampled the joined PCM continuously. FFmpeg warned when asked to read the concatenated files directly. Both chains matched the independent reference lengths and exceeded 0.99999 correlation. libsndfile confirmed 14,912 source frames for the short Vorbis tone and 4,971 output frames after conversion. Two short AAC fixtures round up by one sample compared with FFmpeg.',
'- [Live rotation](rotation4.log) preserved all 16 words in a 4.97 s English clip with a two-second window. [Small token budgets and low gain](page.log) and [18 silence-tail cases](tails2.log) exercised the same clip. [Moonshine](moon.log) returned the reference sentence and diagnosed unsupported requests. These checks do not establish corpus-wide accuracy.',
'- [Apple backend checks](currentmetal.log) passed on the local Mac. [Grouped projections](profilemetal.log) took a median 0.641 ms versus 1.776 ms separately over 25 runs on the same three matrices. This is a kernel measurement. The [synthetic streaming benchmark](stream.json) observed first tentative and confirmed output after 200 and 400 ms of input. The peak retained between pushes was 447,360 bytes, excluding the model and temporary allocations within a push.',
'- [Open-pipe probes](gatedone.log) returned text before EOF at 9.6 s of audio with normal Whisper settings, 31 s without VAD and 10.9 s for Moonshine. With email redaction the first of two utterances was released before EOF and the unresolved final segment waited for EOF. [Padded Moonshine recordings](quietmoon.log) preserved duration and returned one sentence at 1% gain. A silent 21.4 s file produced zero segments.',
'- The [hosted macOS speech job](https://github.com/zig-utils/zig-speech-recognition/actions/runs/52197056684/job/161415902877) passed 128 tests with three skips, both Apple kernel parity checks, the safe build and 20,000 fuzz iterations. The [local default test build](currentdefault.log) passed. The local OS killed compiler processes on independent safe-mode and fuzz builds, so the corresponding results are from hosted CI.',
'- [Library tests](gatetest2.log) and [server tests](sseback.log) include a C smoke test and a stalled SSE peer. [Bun](ssefinal.bun.log) passed seven tests and 43 assertions. [Integration](gatedone.bun.log) checks a live delta before the final upload chunk. [Audio tests](fragidx2.log) passed 303 cases. Build logs count only uncached tests.','',
'## Operating boundaries','',
'- Raw HTTP uploads stream incrementally. Multipart parsing retains bodies under the configured request and aggregate input limits. The default limits are 128 MiB per request, 256 MiB shared input and four hours of decoded audio. Three inference jobs may run at once. Model, inference and output memory are additional.',
'- Full transcript APIs and full SSE completion retain output proportional to transcript length. For bounded output use a callback-only session or delta_only=true with stream=true. Live privacy mode withholds tentative text. An unresolved private suffix over 16 KiB fails explicitly.',
'- Only a forward-only MP4 with media before the movie index can use temporary disk. Its first output can be delayed until EOF. Handles close on return, failure and cooperative cancellation. On systems without anonymous file creation, a hard kill between create and unlink or repeated unlink failure can leave an empty file. Audio is written only after unlink or delete-on-close protection.',
'- Retained forward-only movie indexes, fragment indexes, Ogg packets and MP4 access units have 16 MiB limits. WebM track entries and blocks have 1 MiB limits. Seekable MP4 sample tables are paged. WAV wavl, incompatible description changes and unsupported backward timelines return errors. Reader callbacks must return to observe cancellation.',
'- The session exposes uncertainty on estimated word times. Exhausted decoding can still return an explicit error when smaller retries also fail. The grouped sampler limits simultaneous candidates to four and uses a 128 MiB suffix-cache target. Actual memory depends on model geometry.',''])
notes={
1:'The privacy matcher sees the same Unicode joins that reach the output.',
2:'Negative prediction errors now update the predictor in the correct direction.',
3:'Zero runs carry the sign adjustment into the next residual.',
4:'Link transitions reset the granule clock and preserve the second link.',
5:'Token pages continue in the current context. Incomplete forced windows retry shorter spans.',
7:'The recognizer checks trailing evidence before carrying forward the previous text.',
10:'Both regular and cut AAC fixtures now have zero measured lag.',
12:'Stable alignment takes precedence at forced rotations. Undecided words remain audible to the decoder.',
16:'DC removal and high-pass filtering carry state between blocks. Level controls use bounded blocks.',
19:'Cancellation interrupts and joins the I/O worker before releasing borrowed data.',
22:'An unresolved suffix stops with an explicit error above 16 KiB.',
23:'Aggregate input reservations and a bounded work queue control simultaneous uploads.',
24:'The chunked upload regression requires a transcript delta while the client is still writing.',
25:'Delta-only streams return a summary. Full events serialize incrementally.',
28:'The socket writer waits for readiness and enforces one deadline across all chunks of an event.',
29:'Delta separators follow the final transcript’s Unicode join policy.',
30:'Track decoding continues into fragments and uses their timing and offset information.',
39:'Lossless output is compared with independently generated PCM.',
47:'The server checks the decoded sample position against its duration limit.',
48:'The caller can cap saved media bytes through storage_limit.',
50:'Forward decode-time gaps insert silence. Unsupported timeline reversals fail.',
52:'Unsupported AAC configurations are rejected during parsing.',
55:'Three jobs can run together and share kernel workers.',
56:'JSON and C expose the approximate flag on individual words.',
62:'The default dialogue mix protects phase-inverted speech and weights WAV speaker positions.',
63:'An atomic flag is checked between reader transfers of at most 32 KiB.',
66:'C and Bun can supply synchronous short reads and receive segment callbacks.',
68:'Clients can request just the native or JSON representation.',
74:'Three compatible Metal projections share an upload and completion wait.',
75:'Independent candidates are grouped within a geometry-aware memory target.',
78:'A recording with no detected speech reports und.',
81:'Packed sample sizes are decoded. Incompatible description switches return StreamFormatChanged.',
84:'Verified the original final-granule trim with libsndfile and added a regression test.',
86:'Large seekable tables use pages and unrelated metadata is skipped.',
88:'Linux uses anonymous files where supported. The protected POSIX unlink path retries failure.',
89:'Data chunks share one resampling timeline. Unsupported wavl lists fail explicitly.',
93:'The timing object separates input, queue, inference, publication and wall time.',
94:'Stream completion has separate delivered and failed counters.',
95:'Each worker owns its model and accepts one operation at a time.',
97:'CI uploads a rolling stream benchmark alongside the existing benchmark artifact.',
106:'Live updates include a 64-bit audio position.',
110:'A track ID selects MP4 or WebM audio.',
112:'Speaker history caps accumulated evidence to allow adaptation.',
115:'One monitor tracks active jobs. Each delta uses a single framed buffer and waits for readiness on backpressure.',
120:'The random stream index includes both the fallback attempt and the candidate.'}
notes.update({
6:'Live gating adapts to the noise floor and tracks brief voiced frames between steps.',
8:'Masking recognizes variable card lengths and separators, including across splits.',
9:'Translation is rejected before audio is consumed.',
11:'The byte decoder follows MP4 fragments. It agrees with both file and pipe input.',
13:'Only segments that can still participate in a private identifier need to wait.',
14:'Continuous filtering passes short blocks downstream as they arrive, so the segmentation lookahead can arrive promptly.',
15:'The rolling detector examines new evidence every half second.',
17:'Loop stops trigger recovery and failed text is excluded from future prompts.',
18:'Recovery requires a usable timestamp boundary or another decode attempt.',
20:'A failed callback or output flush aborts the live command.',
21:'Errors after consumption mark a live session failed until reset.',
26:'The byte path uses bounded Ogg packet assembly instead of collecting the entire link.',
27:'A shared monitor checks active requests even before inference emits a segment.',
31:'The recording owns the speaker bank and enforces the requested speaker count across windows.',
32:'Alignment reuses its working memory between passes.',
33:'Draft key and value buffers, scores and verification storage live in the session.',
34:'Beam state, token arrays and scoring buffers are retained for up to eight beams.',
35:'Flush takes pending short-frame activity into account.',
36:'Unsupported language and search choices fail at CLI validation.',
37:'Session initialization rejects a zero token budget before reading input.',
38:'A short tail beyond one model window is split near the window end, avoiding a midpoint split.',
40:'The suffix and its supporting observations survive an aligned slide.',
41:'The CLI diagnoses unavailable word timestamps and diarization before decoding.',
42:'Opus block discard padding is applied at the end of WebM audio.',
43:'VAD settings requiring evidence beyond the model context are rejected explicitly.',
44:'The first accepted speech window sets the recording language. Alignment uses each window’s language.',
45:'Alignment waits for additional confirmed text and enough audio unless rotation is forced.',
46:'A session can reuse feature and encoder output storage across passes.',
49:'The FFI wrapper arranges update ownership before handing back consumed input results.',
51:'The WebM decoder shares track delay and gain handling across input paths.',
53:'Whisper checks cancellation within model execution, including between layers.',
54:'Moonshine checks cancellation during model passes and retries.',
57:'Alignment uses overlapping passes and marks timing estimates when a cut leaves insufficient room.',
58:'Incomplete, looping and discarded attempts cannot seed later windows.',
59:'Reconciled text can be retokenized before it enters the prompt history.',
60:'Reconciliation looks for matching units near the boundary and preserves text when no match exists.',
61:'Beam results keep exhaustion information when a live candidate reaches its limit.',
64:'Attention capture is scoped to the useful alignment region.',
65:'Moonshine retries reuse session workspaces.',
67:'C and Bun expose privacy settings for live sessions.',
69:'Tentative updates carry a change signal so callers can retain the last value.',
70:'Joint matching reserves strong speaker matches across simultaneous assignments.',
71:'Offline cross-attention buffers grow in 256-frame buckets capped at model capacity.',
72:'The feature cache advances across timestamp cuts and recomputes affected edges.',
73:'Independent callers share a worker pool with fair scheduling.',
76:'Minimum speech duration is checked consistently for short clips.',
77:'Causal scoring carries the noise estimate and retained frame decisions through window changes.',
79:'Matching accepts ASR spacing inside contact information.',
80:'Fragment addressing accounts for implicit offsets and preceding payloads.',
82:'The WebM reader splits laced Opus packets before decoding.',
83:'Track timestamps restore forward gaps on the WebM timeline.',
85:'The Ogg reader verifies page integrity and detects missing final pages.',
87:'Replayed samples must lie within saved media extents.',
89:'Data chunks share one resampling timeline. Unsupported wavl lists fail explicitly.',
90:'The WAV paths share extensible format validation and speaker-mask handling.',
91:'Short-turn decisions combine overlapping evidence and leave exact ties unknown.',
96:'Wall timing stays wide and the legacy millisecond field saturates on overflow.',
98:'The internal checked-input path bypasses a second validation pass. Public PCM pushes still validate.',
99:'The PCM path converts multichannel sample blocks with vector operations.',
100:'Live pushes borrow reusable conversion storage for each block.',
101:'Repeated sample-rate phases share cached sinc coefficients.',
102:'Replay reads ahead within verified media ranges.',
103:'The cut search favors a later safe position among equivalent energy minima.',
104:'Rolling Silero detection accepts the configured threshold.',
105:'Aligned rotation trims each saved hypothesis to the surviving suffix.',
107:'Incremental frame activity replaces repeated whole-window silence scans.',
108:'The prompt builder limits external tokens before concatenating history.',
109:'The resampler advances a read position before compacting input.',
111:'A prefix consumer can terminate Ogg decoding early.',
113:'Search validation diagnoses settings that cannot affect the selected schedule.',
114:'The exposed seed combines with window position, including shorter live retries.',
116:'Decode workspaces grow geometrically as prompt lengths increase.',
117:'Draft history retains accepted tokens and rolls back rejected proposals.',
118:'Beam ranking avoids redundant normalization at equal sequence lengths.',
119:'Temperature-one sampling reuses the normalization sum.'})
extra={}
for sha,ranks in [('720091a',[7,16,37]),('eeb65e4',[24,97]),('3063c78',[5,12,40,45,59,60,105,114]),('60ebd2b',[63]),('92fee9b',[25,28,115]),('32586dc',[25,27,28,94,115]),('565aace',[30]),('11f7ce3',[19,24,48]),('3ca4542',[23,24,48,55,63]),('79e4f99',[42,50,51,80,81,82,83,84,86,110,111]),('caa3ffa',[2,3,4,10,11,19,26,30,39,48,52,85,87,88,102]),('92022b6',[55])]:
    for i in ranks:extra.setdefault(i,[]).append(sha)
assert [x['rank'] for x in items]==list(range(1,121))
used=set()
for level in ['P0','P1','P2','P3']:
    group=[x for x in items if x['priority']==level]
    lines+=['## '+level+' · '+str(len(group))+' findings','','| Rank | Audit item | Resolution | Commits |','|---:|---|---|---|']
    for item in group:
        i=item['rank']
        key=item['commit']
        links=[]
        for sha in dict.fromkeys([key]+extra.get(i,[])):
            repo,subject,url=allcommits[sha]
            used.add(sha)
            links.append(f'[{sha}]({url})')
        subject=allcommits[key][1].split(': ',1)[-1]
        note=notes.get(i,subject[:1].upper()+subject[1:]+'.')
        lines.append(f"| {i} | {item['title']} | {note} | {' · '.join(links)} |")
    lines.append('')
assert sum(line.startswith('| ') and line[2].isdigit() for line in lines)==120
(d/'resolution.md').write_text('\n'.join(lines))
print('Additional commits',set(allcommits)-used)
print(collections.Counter(x['priority'] for x in items))
