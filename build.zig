const std = @import("std");
const zon = @import("build.zig.zon");

/// Package/library name used for C ABI libraries and header.
const lib_name = "zig-speech-recognition";
/// Standalone CLI executable name.
const bin_name = "asr";

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const strip = b.option(bool, "strip", "Strip debug info from release artifacts") orelse (optimize == .fast or optimize == .small);
    const lto = b.option(bool, "lto", "Enable full link-time optimization") orelse false;
    const accelerate = b.option(bool, "accelerate", "Link Apple Accelerate BLAS (cblas_sgemm / AMX) on native macOS") orelse false;
    const metal = b.option(bool, "metal", "Link Apple Metal GPU compute shaders on native macOS") orelse false;

    const use_accelerate = accelerate and target.result.os.tag == .macos;
    const use_metal = metal and target.result.os.tag == .macos;

    const options = b.addOptions();
    options.addOption([]const u8, "version", zon.version);
    options.addOption(bool, "use_accelerate", use_accelerate);
    options.addOption(bool, "use_metal", use_metal);

    const unwind_tables = unwindTables(target, strip);
    const error_tracing: ?bool = if (strip) false else null;
    const omit_frame_pointer: ?bool = if (strip) true else null;

    // Pantry dependencies
    const audio_dep = b.dependency("audio", .{ .target = target, .optimize = optimize });
    const mime_dep = b.dependency("mime", .{ .target = target, .optimize = optimize });
    const regex_dep = b.dependency("regex", .{ .target = target, .optimize = optimize });
    const cli_dep = b.dependency("cli", .{ .target = target, .optimize = optimize });
    const http_dep = b.dependency("http", .{ .target = target, .optimize = optimize });

    // Pure-Zig core library module (`speech`): zero libc unless opt-in macOS Accelerate/Metal.
    const lib_mod = b.addModule("speech", .{
        .root_source_file = b.path("src/lib.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .unwind_tables = unwind_tables,
        .error_tracing = error_tracing,
        .omit_frame_pointer = omit_frame_pointer,
        .imports = &.{
            .{ .name = "audio", .module = audio_dep.module("audio") },
            .{ .name = "mime", .module = mime_dep.module("mime") },
            .{ .name = "regex", .module = regex_dep.module("regex") },
        },
    });
    lib_mod.addOptions("build_options", options);
    if (use_accelerate) {
        lib_mod.linkFramework("Accelerate", .{});
    }
    if (use_metal) {
        lib_mod.linkFramework("Metal", .{});
        lib_mod.linkFramework("Foundation", .{});
        lib_mod.linkSystemLibrary("objc", .{});
    }

    // Standalone CLI executable (`asr`) adding zig-cli + zig-http OpenAI SSE server.
    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .unwind_tables = unwind_tables,
        .error_tracing = error_tracing,
        .omit_frame_pointer = omit_frame_pointer,
        .imports = &.{
            .{ .name = "speech", .module = lib_mod },
            .{ .name = "cli", .module = cli_dep.module("zig_cli") },
            .{ .name = "http", .module = http_dep.module("http") },
            .{ .name = "mime", .module = mime_dep.module("mime") },
        },
    });
    const exe = b.addExecutable(.{
        .name = bin_name,
        .root_module = exe_mod,
    });
    if (lto) exe.lto = .full;
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    b.step("run", "Run the asr CLI").dependOn(&run_cmd.step);

    // C ABI: static and shared libraries built from src/capi.zig + include/zig_speech_recognition.h.
    const static_lib = b.addLibrary(.{
        .linkage = .static,
        .name = lib_name,
        .root_module = capiModule(b, target, optimize, lib_mod, strip),
    });
    const shared_lib = b.addLibrary(.{
        .linkage = .dynamic,
        .name = lib_name,
        .root_module = capiModule(b, target, optimize, lib_mod, strip),
    });
    // On macOS the CLI's f128 parsers pull in Zig's compiler-rt archive.
    // An optimized dylib can otherwise use libSystem for expf/log10f.
    // Even a small change in those values can change quantized inputs and
    // the chosen words. Use the same Mach-O archive member as the CLI.
    if (target.result.os.tag == .macos) shared_lib.forceUndefinedSymbol("___divtf3");
    if (lto) shared_lib.lto = .full;
    const lib_step = b.step("lib", "Build static and shared C ABI libraries and install the header");
    lib_step.dependOn(&b.addInstallArtifact(static_lib, .{}).step);
    lib_step.dependOn(&b.addInstallArtifact(shared_lib, .{}).step);
    lib_step.dependOn(&b.addInstallHeaderFile(b.path("include/zig_speech_recognition.h"), "zig_speech_recognition.h").step);

    // Cross-compiled release binaries for 7 platforms.
    const release_step = b.step("release", "Cross-compile release CLI binaries into zig-out/release/<platform>");
    const release_targets = [_]struct { query: []const u8, slug: []const u8 }{
        .{ .query = "x86_64-linux-gnu.2.17", .slug = "linux-x64" },
        .{ .query = "aarch64-linux-gnu.2.17", .slug = "linux-arm64" },
        .{ .query = "x86_64-macos", .slug = "darwin-x64" },
        .{ .query = "aarch64-macos", .slug = "darwin-arm64" },
        .{ .query = "x86_64-windows", .slug = "windows-x64" },
        .{ .query = "aarch64-windows", .slug = "windows-arm64" },
        .{ .query = "x86_64-freebsd", .slug = "freebsd-x64" },
    };
    const rel_options = b.addOptions();
    rel_options.addOption([]const u8, "version", zon.version);
    rel_options.addOption(bool, "use_accelerate", false);
    rel_options.addOption(bool, "use_metal", false);
    for (release_targets) |rt| {
        const parsed = std.Target.Query.parse(.{ .arch_os_abi = rt.query }) catch unreachable;
        const resolved = b.resolveTargetQuery(parsed);
        const rel_unwind = unwindTables(resolved, true);
        const r_audio = b.dependency("audio", .{ .target = resolved, .optimize = .fast });
        const r_mime = b.dependency("mime", .{ .target = resolved, .optimize = .fast });
        const r_regex = b.dependency("regex", .{ .target = resolved, .optimize = .fast });
        const r_cli = b.dependency("cli", .{ .target = resolved, .optimize = .fast });
        const r_http = b.dependency("http", .{ .target = resolved, .optimize = .fast });
        const rel_lib_mod = b.createModule(.{
            .root_source_file = b.path("src/lib.zig"),
            .target = resolved,
            .optimize = .fast,
            .strip = true,
            .unwind_tables = rel_unwind,
            .error_tracing = false,
            .omit_frame_pointer = true,
            .imports = &.{
                .{ .name = "audio", .module = r_audio.module("audio") },
                .{ .name = "mime", .module = r_mime.module("mime") },
                .{ .name = "regex", .module = r_regex.module("regex") },
            },
        });
        rel_lib_mod.addOptions("build_options", rel_options);
        const rel_exe = b.addExecutable(.{
            .name = bin_name,
            .root_module = b.createModule(.{
                .root_source_file = b.path("src/main.zig"),
                .target = resolved,
                .optimize = .fast,
                .strip = true,
                .unwind_tables = rel_unwind,
                .error_tracing = false,
                .omit_frame_pointer = true,
                .imports = &.{
                    .{ .name = "speech", .module = rel_lib_mod },
                    .{ .name = "cli", .module = r_cli.module("zig_cli") },
                    .{ .name = "http", .module = r_http.module("http") },
                    .{ .name = "mime", .module = r_mime.module("mime") },
                },
            }),
        });
        const inst = b.addInstallArtifact(rel_exe, .{
            .dest_dir = .{ .override = .{ .custom = b.fmt("release/{s}", .{rt.slug}) } },
        });
        release_step.dependOn(&inst.step);
    }

    // Tests: library root (recursively testing all submodules), capi, server, main, plus strict C99 smoke test.
    const test_step = b.step("test", "Run Zig and C smoke tests");
    const unit_step = b.step("test-unit", "Run Zig tests only (supports -Dtest-filter)");
    const smoke_step = b.step("test-c", "Run the strict C99 smoke test against the static library");
    test_step.dependOn(unit_step);
    test_step.dependOn(smoke_step);
    const test_filters = b.option([]const []const u8, "test-filter", "Run only tests matching this filter") orelse &.{};
    const Suite = enum { all, library, capi, server, cli };
    const suite = b.option(Suite, "test-suite", "Zig test root (all, library, capi, server, cli)") orelse .all;
    if (suite == .all or suite == .library) unit_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lib_mod, .filters = test_filters })).step);
    if (suite == .all or suite == .capi) unit_step.dependOn(&b.addRunArtifact(b.addTest(.{
        .root_module = capiModule(b, target, optimize, lib_mod, strip),
        .filters = test_filters,
    })).step);
    if (suite == .all or suite == .server) unit_step.dependOn(&b.addRunArtifact(b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/server.zig"),
            .strip = strip,
            .unwind_tables = unwind_tables,
            .error_tracing = error_tracing,
            .omit_frame_pointer = omit_frame_pointer,
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "speech", .module = lib_mod },
                .{ .name = "http", .module = http_dep.module("http") },
                .{ .name = "mime", .module = mime_dep.module("mime") },
            },
        }),
        .filters = test_filters,
    })).step);
    if (suite == .all or suite == .cli) unit_step.dependOn(&b.addRunArtifact(b.addTest(.{
        .root_module = exe_mod,
        .filters = test_filters,
    })).step);

    const c_smoke = b.addExecutable(.{
        .name = "c-smoke",
        .root_module = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true }),
    });
    c_smoke.root_module.addCSourceFile(.{ .file = b.path("tests/c/smoke.c"), .flags = &.{ "-std=c99", "-Wall", "-Wextra", "-Werror" } });
    c_smoke.root_module.addIncludePath(b.path("include"));
    c_smoke.root_module.linkLibrary(static_lib);
    smoke_step.dependOn(&b.addRunArtifact(c_smoke).step);

    // Deterministic fuzzing: `zig build fuzz -Dfuzz-iterations=20000 -Dfuzz-seed=1`.
    const fuzz_optimize: std.lang.Optimize = if (optimize == .debug) .safe else optimize;
    const fuzz_audio = b.dependency("audio", .{ .target = target, .optimize = fuzz_optimize });
    const fuzz_mime = b.dependency("mime", .{ .target = target, .optimize = fuzz_optimize });
    const fuzz_regex = b.dependency("regex", .{ .target = target, .optimize = fuzz_optimize });
    const fuzz_lib_mod = if (fuzz_optimize == optimize) lib_mod else blk: {
        const m = b.createModule(.{
            .root_source_file = b.path("src/lib.zig"),
            .target = target,
            .optimize = fuzz_optimize,
            .strip = strip,
            .unwind_tables = unwind_tables,
            .error_tracing = error_tracing,
            .omit_frame_pointer = omit_frame_pointer,
            .imports = &.{
                .{ .name = "audio", .module = fuzz_audio.module("audio") },
                .{ .name = "mime", .module = fuzz_mime.module("mime") },
                .{ .name = "regex", .module = fuzz_regex.module("regex") },
            },
        });
        m.addOptions("build_options", options);
        break :blk m;
    };
    const fuzz_exe = b.addExecutable(.{
        .name = "fuzz",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/fuzz.zig"),
            .target = target,
            .optimize = fuzz_optimize,
            .strip = strip,
            .unwind_tables = unwind_tables,
            .error_tracing = error_tracing,
            .omit_frame_pointer = omit_frame_pointer,
            .imports = &.{
                .{ .name = "speech", .module = fuzz_lib_mod },
                .{ .name = "mime", .module = fuzz_mime.module("mime") },
            },
        }),
    });
    const run_fuzz = b.addRunArtifact(fuzz_exe);
    const fuzz_iterations = b.option(usize, "fuzz-iterations", "Deterministic fuzz case count") orelse 10_000;
    const fuzz_seed = b.option(u64, "fuzz-seed", "Deterministic fuzz seed") orelse 0x5eed_5eed;
    run_fuzz.addArgs(&.{ b.fmt("{d}", .{fuzz_iterations}), b.fmt("{d}", .{fuzz_seed}) });
    b.step("fuzz", "Run deterministic fuzz cases").dependOn(&run_fuzz.step);

    // Benchmarks with zig-bench: `zig build bench -- zig-out/bench.json`.
    const bench_step = b.step("bench", "Run benchmarks and write a JSON result file");
    if (b.lazyDependency("bench", .{ .target = target, .optimize = .fast })) |bench_dep| {
        const b_audio = b.dependency("audio", .{ .target = target, .optimize = .fast });
        const b_mime = b.dependency("mime", .{ .target = target, .optimize = .fast });
        const b_regex = b.dependency("regex", .{ .target = target, .optimize = .fast });
        const bench_lib_mod = if (optimize == .fast) lib_mod else blk: {
            const m = b.createModule(.{
                .root_source_file = b.path("src/lib.zig"),
                .target = target,
                .optimize = .fast,
                .strip = true,
                .unwind_tables = unwindTables(target, true),
                .error_tracing = false,
                .omit_frame_pointer = true,
                .imports = &.{
                    .{ .name = "audio", .module = b_audio.module("audio") },
                    .{ .name = "mime", .module = b_mime.module("mime") },
                    .{ .name = "regex", .module = b_regex.module("regex") },
                },
            });
            m.addOptions("build_options", options);
            if (use_accelerate) m.linkFramework("Accelerate", .{});
            if (use_metal) {
                m.linkFramework("Metal", .{});
                m.linkFramework("Foundation", .{});
                m.linkSystemLibrary("objc", .{});
            }
            break :blk m;
        };
        const bench_mod = bench_dep.module("bench");
        bench_mod.strip = bench_lib_mod.strip;
        const bench_exe = b.addExecutable(.{
            .name = "bench",
            .root_module = b.createModule(.{
                .root_source_file = b.path("bench/main.zig"),
                .target = target,
                .optimize = .fast,
                .strip = bench_lib_mod.strip,
                .imports = &.{
                    .{ .name = "speech", .module = bench_lib_mod },
                    .{ .name = "bench", .module = bench_mod },
                },
            }),
        });
        const run_bench = b.addRunArtifact(bench_exe);
        run_bench.addPassthruArgs();
        bench_step.dependOn(&run_bench.step);
    }
}

fn capiModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize, lib_mod: *std.Build.Module, strip: bool) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path("src/capi.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .unwind_tables = unwindTables(target, strip),
        .error_tracing = if (strip) false else null,
        .omit_frame_pointer = if (strip) true else null,
        .imports = &.{.{ .name = "speech", .module = lib_mod }},
    });
}

/// Strip unwind tables except on Windows, where SEH and mingw-w64 require them.
fn unwindTables(target: std.Build.ResolvedTarget, strip: bool) ?std.builtin.UnwindTables {
    const needed = target.result.os.tag == .windows;
    return if (strip and !needed) .none else null;
}
