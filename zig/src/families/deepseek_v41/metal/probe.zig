//! Private full-vocabulary diagnostics. The pass owns the snapshots, the target borrows them.
const std = @import("std");
const host = @import("dsv41");
const env = @import("sys").environment;
const Slot = struct {
    start: u64 = 0,
    seed: u64 = 0,
    pos: u64 = 0,
    anchor: u32 = 0,
    n: usize = 0,
    temp: f32 = 0,
    tokens: [16]u32 = undefined,
    conf: [16]f32 = undefined,
};
pub const Probe = struct {
    fd: c_int,
    slots: []Slot,
    base: []f32,
    stride: usize,
    left: usize = 4096,
    pub fn init(a: std.mem.Allocator, slots: usize, v: usize, block: usize) !?Probe {
        const name = env.Process.get(.{}, "TF_DSV41_OVERLAP_LOG") orelse return null;
        if (block > 16) return error.BadProbeBlock;
        const s = try a.alloc(Slot, slots);
        errdefer a.free(s);
        @memset(s, .{});
        const data = try a.alloc(f32, slots * block * v);
        errdefer a.free(data);
        const fd = std.c.open(name.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true }, @as(std.c.mode_t, 0o600));
        if (fd < 0) return error.ProbeOpen;
        return .{ .fd = fd, .slots = s, .base = data, .stride = block * v };
    }
    pub fn deinit(p: *Probe, a: std.mem.Allocator) void {
        _ = std.c.close(p.fd);
        a.free(p.slots);
        a.free(p.base);
    }
    fn put(p: *Probe, bytes: []const u8) !void {
        var i: usize = 0;
        while (i < bytes.len) {
            const wrote = std.c.write(p.fd, bytes[i..].ptr, bytes.len - i);
            if (wrote <= 0) return error.ProbeWrite;
            i += @intCast(wrote);
        }
    }
    pub fn save(p: *Probe, ask: anytype, actual: anytype, base: []const f32, ids: []const u32, conf: []const f32) void {
        const s = &p.slots[ask.slot];
        s.n = 0;
        if (p.left == 0 or actual.sampled == 0 or ids.len > 16) return;
        s.* = .{ .start = ask.start, .seed = actual.seed, .pos = actual.pos0, .anchor = ask.anchor, .temp = actual.t, .n = ids.len };
        @memcpy(s.tokens[0..ids.len], ids);
        @memcpy(s.conf[0..ids.len], conf);
        @memcpy(p.base[ask.slot * p.stride ..][0..base.len], base);
    }
    pub fn observe(p: *Probe, g: host.iface.Segment, lg: []const f32, out: []const u32, v: usize) !void {
        const s = &p.slots[g.slot];
        defer s.n = 0;
        const sm = g.sampling orelse return;
        if (p.left == 0 or s.n == 0 or g.start != s.start or g.tokens[0] != s.anchor or g.parents != null or g.masks.len != 0 or sm.temperature <= 0 or sm.top_k != 0 or sm.top_p != 1 or sm.min_p != 0) return;
        const k = @min(s.n, g.tokens.len - 1);
        if (!std.mem.eql(u32, s.tokens[0..k], g.tokens[1..][0..k])) return;
        for (0..@min(s.n, k + 1)) |i| {
            if (p.left == 0) break;
            const prev = if (i == 0) s.anchor else s.tokens[i - 1];
            const h = [_]u64{ 0x4453504b01, v, s.seed, s.pos + i, sm.seed, g.draws[i], g.start, i, k, prev, s.tokens[i], out[i], g.slot };
            const f = [_]f32{ s.temp, @floatCast(sm.temperature), s.conf[i] };
            try p.put(std.mem.sliceAsBytes(&h));
            try p.put(std.mem.sliceAsBytes(&f));
            try p.put(std.mem.sliceAsBytes(p.base[g.slot * p.stride + i * v ..][0..v]));
            try p.put(std.mem.sliceAsBytes(lg[i * v ..][0..v]));
            p.left -= 1;
            if (out[i] != s.tokens[i]) break;
        }
    }
};
