const std = @import("std");
pub const FileId = struct { volume: u64, inode: std.Io.File.INode };
pub fn fileId(io: std.Io, path: []const u8) !?FileId {
    const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
    return try identity(io, path, null, st.inode);
}

pub fn redirected(io: std.Io) !?FileId {
    const file = std.Io.File.stdin();
    const st = try file.stat(io);
    if (st.kind != .file) return null;
    return try identity(io, "", file, st.inode);
}

fn identity(io: std.Io, path: []const u8, open: ?std.Io.File, inode: std.Io.File.INode) !FileId {
    var volume: u64 = 0;
    const os = @import("builtin").os.tag;
    if (os == .linux or os == .macos or os == .freebsd) {
        const name = try std.posix.toPosixPath(path);
        if (os == .linux) {
            const linux = std.os.linux;
            var x: linux.Statx = undefined;
            if (linux.errno(linux.statx(if (open) |f| f.handle else linux.AT.FDCWD, &name, if (open != null) linux.AT.EMPTY_PATH else 0, .{ .INO = true }, &x)) == .SUCCESS)
                volume = (@as(u64, x.dev_major) << 32) | x.dev_minor
            else
                return error.StatFailed;
        } else {
            var info: std.c.Stat = undefined;
            if ((if (open) |f| std.c.fstat(f.handle, &info) else std.c.stat(&name, &info)) != 0) return error.StatFailed;
            volume = @intCast(info.dev);
        }
    } else if (os == .windows) {
        const w = std.os.windows;
        const handle = open orelse try std.Io.Dir.cwd().openFile(io, path, .{});
        defer if (open == null) handle.close(io);
        var status: w.IO_STATUS_BLOCK = undefined;
        var buffer: [1024]u8 align(@alignOf(w.FILE.FS_VOLUME_INFORMATION)) = undefined;
        const info: *w.FILE.FS_VOLUME_INFORMATION = @ptrCast(&buffer);
        switch (w.ntdll.NtQueryVolumeInformationFile(handle.handle, &status, info, buffer.len, .Volume)) {
            .SUCCESS, .BUFFER_OVERFLOW => volume = info.VolumeSerialNumber,
            else => return error.StatFailed,
        }
    }
    return .{ .volume = volume, .inode = inode };
}
