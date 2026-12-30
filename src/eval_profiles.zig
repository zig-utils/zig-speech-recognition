//! Opt-in input conventions. Technical comparisons retain spelling, unit
//! case and operator tokens. Spoken comparisons run before ordinary folding.
const std = @import("std");
const A = std.mem.Allocator;
const Text = []const u8;
const List = std.ArrayList(u8);
const eq = std.ascii.eqlIgnoreCase;
const Pair = [2]Text;
pub const Profile = enum { standard, technical, spoken, spoken_dmy };

fn uint(s: Text) ?u32 {
    if (s.len == 0 or std.mem.indexOfNone(u8, s, "0123456789") != null) return null;
    return std.fmt.parseInt(u32, s, 10) catch null;
}
fn first(s: Text) Text {
    return s[0 .. std.mem.indexOfScalar(u8, s, ' ') orelse s.len];
}
fn after(s: Text) Text {
    const n = first(s).len;
    return s[@min(n + 1, s.len)..];
}
fn write(a: A, out: *List, s: Text) !void {
    if (out.items.len != 0) try out.append(a, ' ');
    try out.appendSlice(a, s);
}
fn replacement(s: Text, pairs: []const Pair) ?Text {
    for (pairs) |p| if (eq(s, p[0])) return p[1];
    return null;
}
const months = [_]Text{ "january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december" };
fn month(s: Text) ?usize {
    const w = std.mem.trimEnd(u8, s, ".");
    for (months, 1..) |m, i| if (eq(m, w) or eq(m[0..3], w)) return i;
    return null;
}
fn ordinalDay(s: Text) ?u32 {
    for ([_]Text{ "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth", "nineteenth", "twentieth" }, 1..) |w, i| if (eq(w, s)) return @intCast(i);
    return uint(std.mem.trimEnd(u8, s, "stndrh"));
}
fn date(a: A, out: *List, s: Text, dmy: bool) !?usize {
    const w = first(s);
    if (std.mem.countScalar(u8, w, '/') == 2) {
        var it = std.mem.splitScalar(u8, w, '/');
        const l = uint(it.next().?) orelse return null;
        const r = uint(it.next().?) orelse return null;
        const y = uint(it.next().?) orelse return null;
        const m = if (dmy) r else l;
        const d = if (dmy) l else r;
        if (y < 1000 or y > 9999 or m < 1 or m > 12 or d == 0 or d > std.time.epoch.getDaysInMonth(@intCast(y), @fromBackingInt(@intCast(m)))) return null;
        try out.print(a, " {s} {d} {d}", .{ months[m - 1], d, y });
        return w.len;
    }
    const next = first(after(s));
    if (month(w)) |m| {
        if (ordinalDay(next)) |d| {
            try out.print(a, " {s} {d}", .{ months[m - 1], d });
            return w.len + 1 + next.len;
        }
        if (w.len <= 4) {
            try write(a, out, months[m - 1]);
            return w.len;
        }
    }
    if (ordinalDay(w)) |d| if (month(next)) |m| {
        try out.print(a, " {s} {d}", .{ months[m - 1], d });
        return w.len + 1 + next.len;
    };
    return null;
}
const units = [_][3]Text{
    .{ "hr", "hour", "hours" },                                 .{ "min", "minute", "minutes" },                          .{ "sec", "second", "seconds" },                          .{ "ns", "nanosecond", "nanoseconds" },
    .{ "in", "inch", "inches" },                                .{ "oz", "ounce", "ounces" },                             .{ "fl oz", "fluid ounce", "fluid ounces" },              .{ "gal", "gallon", "gallons" },
    .{ "tbsp", "tablespoon", "tablespoons" },                   .{ "tsp", "teaspoon", "teaspoons" },                      .{ "bpm", "beat per minute", "beats per minute" },        .{ "rpm", "revolution per minute", "revolutions per minute" },
    .{ "GB/s", "gigabyte per second", "gigabytes per second" }, .{ "Gb/s", "gigabit per second", "gigabits per second" }, .{ "Gbps", "gigabit per second", "gigabits per second" },
    .{ "kΩ", "kiloohm", "kiloohms" },
    .{ "μF", "microfarad", "microfarads" },
    .{ "µF", "microfarad", "microfarads" },
    .{ "mAh", "milliamp hour", "milliamp hours" },              .{ "kPa", "kilopascal", "kilopascals" },                  .{ "mol", "mole", "moles" },                              .{ "mA", "milliamp", "milliamps" },
    .{ "MA", "megaamp", "megaamps" },                           .{ "mV", "millivolt", "millivolts" },                     .{ "MV", "megavolt", "megavolts" },                       .{ "mL", "milliliter", "milliliters" },
    .{ "ML", "megaliter", "megaliters" },                       .{ "Pa", "pascal", "pascals" },                           .{ "pA", "picoamp", "picoamps" },                         .{ "TB", "terabyte", "terabytes" },
    .{ "Tb", "terabit", "terabits" },                           .{ "nm", "nanometer", "nanometers" },                     .{ "Nm", "newton meter", "newton meters" },               .{ "cal", "calorie", "calories" },
    .{ "Cal", "kilocalorie", "kilocalories" },                  .{ "g", "gram", "grams" },                                .{ "G", "gauss", "gauss" },                               .{ "MiB/s", "mebibyte per second", "mebibytes per second" },
    .{ "Mib/s", "mebibit per second", "mebibits per second" },  .{ "bps", "bit per second", "bits per second" },          .{ "Bps", "byte per second", "bytes per second" },
};
const common = [_]Pair{
    .{ "mon.", "monday" },        .{ "tue.", "tuesday" },        .{ "wed.", "wednesday" },  .{ "thu.", "thursday" }, .{ "fri.", "friday" },           .{ "sat.", "saturday" },  .{ "sun.", "sunday" },
    .{ "utc", "universal time" }, .{ "inc.", "incorporated" },   .{ "co.", "company" },     .{ "ltd.", "limited" },  .{ "approx.", "approximately" }, .{ "etc.", "et cetera" }, .{ "p.s.", "postscript" },
    .{ "w/o", "without" },        .{ "b/c", "because" },         .{ "e-mail", "email" },    .{ "wi-fi", "wifi" },    .{ "u.s.a.", "U S A" },          .{ "ph.d.", "Ph D" },     .{ "gotcha", "got you" },
    .{ "lemme", "let me" },       .{ "i'mma", "i am going to" }, .{ "twice", "two times" },
    .{ "π", "pi" },
    .{ "∞", "infinity" },
    .{ "≥", "greater than or equal to" },
    .{ "≤", "less than or equal to" },
    .{ "×", "times" },
};
fn starts(s: Text, word: Text) bool {
    return std.mem.startsWith(u8, s, word) and (s.len == word.len or s[word.len] == ' ');
}
fn numberWord(w: Text) ?u32 {
    return uint(w) orelse @intCast(@import("eval.zig").smallNumber(w) orelse return null);
}
fn clockValue(a: A, out: *List, v: u32) !void {
    const ones = [_]Text{ "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen" };
    if (v < 20) return write(a, out, ones[v]);
    try write(a, out, ([_]Text{ "twenty", "thirty", "forty", "fifty" })[v / 10 - 2]);
    if (v % 10 != 0) try write(a, out, ones[v % 10]);
}
fn english(a: A, out: *List, s: Text, dmy: bool) !?usize {
    const w = first(s);
    const tail = after(s);
    const next = first(tail);
    if (try date(a, out, s, dmy)) |used| return used;
    if (starts(s, "half a dozen")) {
        try write(a, out, "6");
        return "half a dozen".len;
    }
    if (std.mem.startsWith(u8, w, "US$") and uint(w[3..]) != null) {
        try out.print(a, " {s} US dollar{s}", .{ w[3..], if (eq(w[3..], "1")) @as(Text, "") else "s" });
        return w.len;
    }
    if (numberWord(w)) |n| {
        if (eq(next, "dozen") or eq(next, "score")) {
            try out.print(a, " {d}", .{@as(u64, n) * @as(u64, if (eq(next, "dozen")) 12 else 20)});
            return w.len + 1 + next.len;
        }
        if (n == 60 and (eq(next, "min") or eq(next, "minutes"))) {
            try write(a, out, "one hour");
            return w.len + 1 + next.len;
        }
        if (n >= 1 and n <= 12 and (eq(next, "p.m.") or eq(next, "a.m."))) {
            const period: Text = if (eq(next, "p.m.")) (if (n == 12) "noon" else if (n < 6) "in the afternoon" else "in the evening") else if (n == 12) "midnight" else "in the morning";
            if (n != 12) try write(a, out, w);
            try write(a, out, period);
            return w.len + 1 + next.len;
        }
        for (units) |unit| if (starts(tail, unit[0])) {
            if (eq(unit[0], "in") and after(tail).len > 0) continue;
            try write(a, out, w);
            try write(a, out, unit[if (n == 1) @as(usize, 1) else 2]);
            return w.len + 1 + unit[0].len;
        };
        if ((next.len > 0 and eq(first(after(tail)), "rd."))) {
            if (uint(w) != null) {
                for (w) |digit| try out.print(a, " {c}", .{digit});
                try write(a, out, next);
                try write(a, out, "road");
                return w.len + 1 + next.len + 4;
            }
        }
    }
    if (std.mem.indexOfScalar(u8, w, ':')) |k| {
        const h = uint(w[0..k]) orelse return null;
        const rem = w[k + 1 ..];
        if (std.mem.indexOfScalar(u8, rem, ':')) |p| {
            const m = uint(rem[0..p]) orelse return null;
            const sec = uint(rem[p + 1 ..]) orelse return null;
            if (h >= 24 or m >= 60 or sec >= 60) return null;
            try clockValue(a, out, h);
            try clockValue(a, out, m);
            try write(a, out, "and");
            try clockValue(a, out, sec);
            try write(a, out, if (sec == 1) "second" else "seconds");
        } else if (rem.len == 1 and uint(rem) != null) try out.print(a, " {d} to {s}", .{ h, rem }) else if (eq(rem, "00") and eq(next, "UTC")) try out.print(a, " {d}", .{h}) else return null;
        return w.len;
    }
    if (std.mem.startsWith(u8, w, "√") and uint(w["√".len..]) != null) {
        try out.print(a, " square root of {s}", .{w["√".len..]});
        return w.len;
    }
    for ([_]Pair{ .{ "³", "cubed" }, .{ "²", "squared" }, .{ "!", "factorial" } }) |p| {
        if (!std.mem.endsWith(u8, w, p[0])) continue;
        const num = w[0 .. w.len - p[0].len];
        if (uint(num) == null) continue;
        try write(a, out, num);
        try write(a, out, p[1]);
        return w.len;
    }
    if (std.mem.indexOfAny(u8, w, "eE")) |k| if (uint(w[0..k]) != null and w.len > k + 1) {
        const power = std.fmt.parseInt(i16, w[k + 1 ..], 10) catch return null;
        try out.print(a, " {s} times ten to the {s}{d}", .{ w[0..k], if (power < 0) @as(Text, "minus ") else "", @abs(power) });
        return w.len;
    };
    if (std.mem.startsWith(u8, w, "’") or w[0] == 39) {
        const digits = w[if (w[0] == 39) @as(usize, 1) else "’".len..];
        if (digits.len == 3 and digits[1] == '0' and digits[2] == 's' and std.ascii.isDigit(digits[0])) {
            try write(a, out, ([_]Text{ "zeros", "teens", "twenties", "thirties", "forties", "fifties", "sixties", "seventies", "eighties", "nineties" })[digits[0] - '0']);
            return w.len;
        }
    }
    if (next.len == 0 or std.ascii.isUpper(next[0])) if (replacement(w, &.{ .{ "rev.", "reverend" }, .{ "sen.", "senator" }, .{ "gen.", "general" } })) |term| {
        try write(a, out, term);
        return w.len;
    };
    if (std.mem.eql(u8, w, "NaCl")) {
        try write(a, out, "sodium chloride");
        return w.len;
    }
    if (std.ascii.isUpper(w[0]) and std.mem.indexOf(u8, w, "₀"[0..2]) != null and std.unicode.utf8ValidateSlice(w)) {
        var scan = (std.unicode.Utf8View.init(w) catch unreachable).iterator();
        while (scan.nextCodepoint()) |cp| {
            if (cp >= 0x2080 and cp <= 0x2089) break;
        } else return null;
        var it = (std.unicode.Utf8View.init(w) catch unreachable).iterator();
        while (it.nextCodepoint()) |cp| {
            if (cp >= 0x2080 and cp <= 0x2089) try out.print(a, " {d}", .{cp - 0x2080}) else if (cp < 128 and std.ascii.isUpper(@intCast(cp))) try out.print(a, " {c}", .{@as(u8, @intCast(cp))}) else try out.print(a, "{u}", .{cp});
        }
        return w.len;
    }
    // A plain numeric dimension retains the standard "by" reading.
    if (eq(w, "×") and uint(next) != null) return null;
    if (replacement(w, &common)) |term| {
        try write(a, out, term);
        return w.len;
    }
    return null;
}

// The compact lexicons supply composable building blocks, not transcript
// rewrites. A run ends before a second units word or an incomplete joiner.
const Lex = struct { code: Text, ones: Text, tens: Text, more: Text = "", link: Text = "" };
const lexicons = [_]Lex{
    .{ .code = "fr", .ones = "zéro un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize", .tens = "vingt trente quarante cinquante soixante", .more = "une=1 quatre-vingts=80 quatre-vingt=80 quatre-vingt-dix=90 cent=100 cents=100 mille=1000", .link = "et" },
    .{ .code = "es", .ones = "cero uno dos tres cuatro cinco seis siete ocho nueve diez", .tens = "veinte treinta cuarenta cincuenta sesenta setenta ochenta noventa", .more = "un=1 una=1 cien=100 ciento=100 doscientos=200 mil=1000 millón=1000000", .link = "y" },
    .{ .code = "pt", .ones = "zero um dois três quatro cinco seis sete oito nove dez", .tens = "vinte trinta quarenta cinquenta sessenta setenta oitenta noventa", .more = "uma=1 cem=100 cento=100 duzentos=200 trezentos=300 mil=1000 milhão=1000000 milhões=1000000", .link = "e" },
    .{ .code = "it", .ones = "zero uno due tre quattro cinque sei sette otto nove dieci", .tens = "venti trenta quaranta cinquanta sessanta settanta ottanta novanta", .more = "tré=3 cento=100 mille=1000 mila=1000" },
    .{ .code = "de", .ones = "null ein zwei drei vier fünf sechs sieben acht neun zehn", .tens = "zwanzig dreißig vierzig fünfzig sechzig siebzig achtzig neunzig", .more = "eins=1 hundert=100 tausend=1000" },
    .{ .code = "nl", .ones = "nul een twee drie vier vijf zes zeven acht negen tien", .tens = "twintig dertig veertig vijftig zestig zeventig tachtig negentig", .more = "honderd=100 duizend=1000" },
    .{ .code = "pl", .ones = "zero jeden dwa trzy cztery pięć sześć siedem osiem dziewięć dziesięć", .tens = "dwadzieścia trzydzieści czterdzieści pięćdziesiąt sześćdziesiąt siedemdziesiąt osiemdziesiąt dziewięćdziesiąt", .more = "sto=100 tysiąc=1000" },
    .{ .code = "ru", .ones = "ноль один два три четыре пять шесть семь восемь девять десять", .tens = "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто", .more = "сто=100 двести=200 триста=300 тысяча=1000" },
    .{ .code = "uk", .ones = "нуль один два три чотири п’ять шість сім вісім дев’ять десять", .tens = "двадцять тридцять сорок", .more = "п'ять=5 сто=100" },
    .{ .code = "el", .ones = "μηδέν ένα δύο τρία τέσσερα πέντε έξι επτά οκτώ εννέα δέκα", .tens = "είκοσι τριάντα σαράντα πενήντα εξήντα εβδομήντα ογδόντα ενενήντα" },
    .{ .code = "tr", .ones = "sıfır bir iki üç dört beş altı yedi sekiz dokuz on", .tens = "yirmi otuz kırk elli altmış yetmiş seksen doksan", .more = "yüz=100 bin=1000" },
    .{ .code = "ar", .ones = "صفر واحد اثنان ثلاثة أربعة خمسة ستة سبعة ثمانية تسعة عشرة", .tens = "عشرون ثلاثون أربعون خمسون ستون سبعون ثمانون تسعون" },
    .{ .code = "fa", .ones = "صفر یک دو سه چهار پنج شش هفت هشت نه ده", .tens = "بیست سی چهل پنجاه شصت هفتاد هشتاد نود", .link = "و" },
    .{ .code = "he", .ones = "אפס אחת שתיים שלוש ארבע חמש שש שבע שמונה תשע עשר", .tens = "עשרים שלושים ארבעים חמישים שישים שבעים שמונים תשעים", .more = "אחד=1 שניים=2" },
    .{ .code = "hi", .ones = "शून्य एक दो तीन चार पाँच छह सात आठ नौ दस", .tens = "बीस तीस चालीस पचास साठ सत्तर अस्सी नब्बे", .more = "पच्चीस=25 सौ=100 हज़ार=1000 लाख=100000" },
    .{ .code = "bn", .ones = "শূন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয় দশ", .tens = "বিশ ত্রিশ চল্লিশ পঞ্চাশ", .more = "পঁচিশ=25 একশ=100" },
    .{ .code = "ta", .ones = "பூஜ்ஜியம் ஒன்று இரண்டு மூன்று நான்கு ஐந்து ஆறு ஏழு எட்டு ஒன்பது பத்து", .tens = "இருபது முப்பது நாற்பது ஐம்பது அறுபது எழுபது எண்பது தொண்ணூறு" },
    .{ .code = "ko", .ones = "영 한 두 세 네 다섯 여섯 일곱 여덟 아홉 열", .tens = "스물 서른 마흔 쉰 예순 일흔 여든 아흔" },
    .{ .code = "vi", .ones = "không một hai ba bốn năm sáu bảy tám chín mười", .tens = "", .more = "mốt=1 lăm=5 mươi=10 trăm=100 nghìn=1000" },
    .{ .code = "id", .ones = "nol satu dua tiga empat lima enam tujuh delapan sembilan sepuluh", .tens = "", .more = "puluh=10 ratus=100 ribu=1000" },
    .{ .code = "sw", .ones = "sifuri moja mbili tatu nne tano sita saba nane tisa kumi", .tens = "ishirini thelathini arobaini hamsini sitini sabini themanini tisini", .more = "mia=100 elfu=1000", .link = "na" },
    .{ .code = "th", .ones = "ศูนย์ หนึ่ง สอง สาม สี่ ห้า หก เจ็ด แปด เก้า สิบ", .tens = "", .more = "ร้อย=100 พัน=1000 หมื่น=10000 แสน=100000 ล้าน=1000000" },
};
fn lookup(l: Lex, w: Text) ?u32 {
    for ([_]Text{ l.ones, l.tens }, 0..) |words, k| {
        var it = std.mem.tokenizeScalar(u8, words, ' ');
        var n: u32 = 0;
        while (it.next()) |term| : (n += 1) if (eq(term, w)) return if (k == 0) n else (n + 2) * 10;
    }
    var extra = std.mem.tokenizeScalar(u8, l.more, ' ');
    while (extra.next()) |pair| {
        const sep = std.mem.indexOfScalar(u8, pair, '=').?;
        if (eq(pair[0..sep], w)) return uint(pair[sep + 1 ..]);
    }
    return null;
}
fn numeral(l: Lex, w: Text, depth: usize) ?u32 {
    if (w.len == 0 or w.len > 80 or depth > 4) return null;
    if (lookup(l, w)) |v| return v;
    if (eq(l.code, "he") and std.mem.startsWith(u8, w, "ו")) return lookup(l, w["ו".len..]);
    if (eq(l.code, "ar") and std.mem.startsWith(u8, w, "و")) return lookup(l, w["و".len..]);
    if (!(eq(l.code, "de") or eq(l.code, "it") or eq(l.code, "nl") or eq(l.code, "ko") or eq(l.code, "th"))) return null;
    for ([_]Text{ "tausend", "duizend", "mila", "พัน", "hundert", "honderd", "cento", "ร้อย" }) |scale| {
        const factor = lookup(l, scale) orelse continue;
        const i = std.ascii.findIgnoreCase(w, scale) orelse continue;
        const before = if (i == 0) 1 else numeral(l, w[0..i], depth + 1) orelse return null;
        const suffix = w[i + scale.len ..];
        const rest = if (suffix.len == 0) 0 else numeral(l, suffix, depth + 1) orelse return null;
        if (before >= factor or rest >= factor) return null;
        return before * factor + rest;
    }
    var tens = std.mem.tokenizeScalar(u8, l.tens, ' ');
    while (tens.next()) |t| {
        if (!std.ascii.startsWithIgnoreCase(w, t)) continue;
        const unit = lookup(l, w[t.len..]) orelse continue;
        if (unit > 0 and unit < 10) return (lookup(l, t) orelse continue) + unit;
    }
    return null;
}
const Num = struct { len: usize, value: u64 };
fn parseLocal(l: Lex, s: Text) ?Num {
    var v: u64 = numeral(l, first(s), 0) orelse return null;
    var end = first(s).len;
    var prev = v;
    var large: u64 = 0;
    for (0..12) |_| {
        if (end >= s.len) break;
        var rest = s[end + 1 ..];
        const linked = l.link.len > 0 and eq(first(rest), l.link);
        if (linked) rest = after(rest);
        const w = first(rest);
        const part = numeral(l, w, 0) orelse break;
        if (eq(l.code, "sw") and prev >= 100 and part < 10) v *= part else if (eq(l.code, "ar") and prev < 10 and part >= 20 and part < 100) v += part else if (part >= 1000 and v < part and !linked) {
            large += v * part;
            v = 0;
        } else if (prev < 10 and !linked and (part == 100 or (part == 10 and (eq(w, "mươi") or eq(w, "puluh"))))) v += prev * (part - 1) else if ((prev >= 100 and part < prev) or (prev >= 10 and prev % 10 == 0 and part > 0 and (part < 10 or (eq(l.code, "fr") and prev == 60 and part <= 19)))) v += part else break;
        prev = part;
        end = s.len - rest.len + w.len;
    }
    return .{ .len = end, .value = large + v };
}
fn hanNumber(s: Text) ?u64 {
    if (s.len == 0 or s.len > 96) return null;
    var it = (std.unicode.Utf8View.init(s) catch return null).iterator();
    var total: u64 = 0;
    var block: u64 = 0;
    var digit: ?u64 = null;
    var previous: u64 = 10000;
    var scale: u64 = 1000000000;
    while (it.nextCodepoint()) |cp| {
        const factor: u64 = switch (cp) {
            '十', '십' => 10,
            '百', '백' => 100,
            '千', '천' => 1000,
            '万', '萬', '만' => 10000,
            '亿', '億', '억' => 100000000,
            else => {
                const d: u64 = switch (cp) {
                    '零', '〇', '영' => 0,
                    '一', '일' => 1,
                    '二', '이' => 2,
                    '三', '삼' => 3,
                    '四', '사' => 4,
                    '五', '오' => 5,
                    '六', '육' => 6,
                    '七', '칠' => 7,
                    '八', '팔' => 8,
                    '九', '구' => 9,
                    else => return null,
                };
                if (digit != null and digit.? != 0) return null;
                digit = d;
                continue;
            },
        };
        if (factor >= 10000) {
            if (factor >= scale) return null;
            total += (block + (digit orelse 0)) * factor;
            block = 0;
            previous = 10000;
            scale = factor;
        } else {
            if (factor >= previous) return null;
            block += (digit orelse 1) * factor;
            previous = factor;
        }
        digit = null;
    }
    return total + block + (digit orelse 0);
}
fn east(a: A, out: *List, w: Text, lang: Text) !bool {
    if (eq(lang, "zh")) {
        if (std.mem.startsWith(u8, w, "百分之")) if (hanNumber(w["百分之".len..])) |n| {
            try out.print(a, " {d}%", .{n});
            return true;
        };
        if (std.mem.indexOf(u8, w, "分之")) |i| {
            const den = hanNumber(w[0..i]) orelse return false;
            const num = hanNumber(w[i + "分之".len ..]) orelse return false;
            if (den == 0) return false;
            try out.print(a, " {d}/{d}", .{ num, den });
            return true;
        }
        if (std.mem.endsWith(u8, w, "点半")) if (hanNumber(w[0 .. w.len - "点半".len])) |n| {
            if (n > 23) return false;
            try out.print(a, " {d}:30", .{n});
            return true;
        };
    }
    if (eq(lang, "ja")) {
        for ([_]Text{ "令和", "平成", "昭和" }, [_]u64{ 2018, 1988, 1925 }, [_]u64{ 81, 31, 64 }) |era, base, limit| {
            if (std.mem.startsWith(u8, w, era) and std.mem.endsWith(u8, w, "年")) {
                const part = w[era.len .. w.len - "年".len];
                const year = if (eq(part, "元")) 1 else hanNumber(part) orelse return false;
                if (year == 0 or year > limit) return false;
                try out.print(a, " {d}年", .{year + base});
                return true;
            }
        }
        if (std.mem.indexOf(u8, w, "億") == null) {
            var it = (std.unicode.Utf8View.init(w) catch return false).iterator();
            try out.append(a, ' ');
            while (it.nextCodepoint()) |cp| try out.print(a, "{u}", .{if (cp >= 0x3041 and cp <= 0x3096) cp + 0x60 else cp});
            return true;
        }
    }
    if (eq(lang, "ko") and std.mem.indexOf(u8, w, "십") == null and std.mem.indexOf(u8, w, "백") == null and std.mem.indexOf(u8, w, "천") == null) return false;
    if (hanNumber(w)) |n| {
        try out.print(a, " {d}", .{n});
        return true;
    }
    return false;
}

fn localized(a: A, out: *List, s: Text, lang: Text) !?usize {
    const w = first(s);
    if (eq(lang, "zh") or eq(lang, "ko") or eq(lang, "ja")) if (try east(a, out, w, lang)) return w.len;
    if (eq(lang, "fr")) {
        if (replacement(w, &.{ .{ "Mme", "madame" }, .{ "M.", "monsieur" }, .{ "1er", "premier" }, .{ "kg", "kilogrammes" } })) |v| {
            try write(a, out, v);
            return w.len;
        }
        if (std.mem.indexOfScalar(u8, w, ',')) |k| if (uint(w[0..k]) != null and uint(w[k + 1 ..]) != null) {
            try out.print(a, " {s} virgule {s}", .{ w[0..k], w[k + 1 ..] });
            return w.len;
        };
    }
    if (eq(lang, "de")) {
        if (eq(w, "€")) {
            try write(a, out, "Euro");
            return w.len;
        }
        if (starts(s, "z. B.")) {
            try write(a, out, "zum Beispiel");
            return 5;
        }
    }
    if (eq(lang, "es")) if (replacement(w, &.{ .{ "1.ª", "primera" }, .{ "1.º", "primero" }, .{ "Sr.", "señor" }, .{ "Sra.", "señora" } })) |v| {
        try write(a, out, v);
        return w.len;
    };
    for (lexicons) |l| if (eq(lang, l.code)) {
        const num = parseLocal(l, s) orelse return null;
        try out.print(a, " {d}", .{num.value});
        if (eq(lang, "ko") and starts(after(s[0..]), "시")) {
            try out.appendSlice(a, "시");
            return num.len + 1 + "시".len;
        }
        return num.len;
    };
    return null;
}

pub fn prepare(a: A, raw: Text, lang: Text, profile: Profile) ![]u8 {
    var clean: List = .empty;
    defer clean.deinit(a);
    var it = std.mem.tokenizeAny(u8, raw, " \t\r\n");
    while (it.next()) |w| try write(a, &clean, w);
    if (profile == .technical) return clean.toOwnedSlice(a);
    var out: List = .empty;
    errdefer out.deinit(a);
    var rest: Text = clean.items;
    while (rest.len > 0) {
        const used = if (eq(lang, "en")) try english(a, &out, rest, profile == .spoken_dmy) else try localized(a, &out, rest, lang);
        if (used) |n| rest = rest[@min(n + 1, rest.len)..] else {
            try write(a, &out, first(rest));
            rest = after(rest);
        }
    }
    return out.toOwnedSlice(a);
}
