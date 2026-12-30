from pathlib import Path

p=Path('src/audio/ingest.zig')
s=p.read_text().replace('    /// Conditioning is independent of transport packet sizes. A window is at\n    /// most one Whisper context and only the last window can be short.', '    /// Filtering is continuous. Only level measurement needs a whole block.').replace('        const window = 30 * TARGET_SAMPLE_RATE;', '        const window = if (self.opts.normalize_peak or self.opts.normalize_rms) level_window else @min(block.len, 4096);').replace('            if (self.samples.items.len == window) try self.flush();','            if (self.samples.items.len == window or (!self.opts.normalize_peak and !self.opts.normalize_rms)) try self.flush();').replace('        preprocess(self.samples.items,', '        if (self.samples.items.len == 0) return;\n        preprocess(self.samples.items,')
s=s.replace('const Highpass = struct', 'const level_window: usize = TARGET_SAMPLE_RATE;\nconst Highpass = struct').replace('    preprocess(samples, opts, &filter);','''    var i: usize = 0;
    while (i < samples.len) : (i += level_window) preprocess(samples[i..@min(samples.len,i+level_window)],opts,&filter);''')
i=s.index('    if (opts.remove_dc) {',s.index('fn preprocess('));j=s.index('        var prev_x:',i)
s=s[:i]+'''    if (opts.highpass_80hz or opts.remove_dc) {
        // A single continuous RC filter rejects DC at 10 Hz or rumble at 80 Hz.
        const alpha: f32 = if (opts.highpass_80hz) 0.9695 else 0.9960884;
'''+s[j:]
p.write_text(s)
p=Path('README.md')
s=p.read_text().replace('DC removal and optional level normalization use 30-second windows. The\nhigh-pass filter and Silero VAD carry state across windows.', 'DC removal, high-pass filtering and Silero VAD carry state across packets.\nOptional level normalization measures one second at a time.')
p.write_text(s)

