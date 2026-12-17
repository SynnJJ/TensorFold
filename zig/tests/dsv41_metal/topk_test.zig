//! Split decode top-512 against the one-group kernel, including the broad-bin fallback.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const fixture = @import("fixture.zig");
const g = pkg.pipelines.glue;

test "dsv41 split top-512 matches stable selection across decode widths and rows" {
    const r = try fixture.Rig.init(std.testing.allocator, std.testing.io, 1280, 777);
    defer r.deinit();
    const max = 262144;
    const scores = try r.device.buffer(8 * max * 4, mtl.ResourceOptions.shared);
    defer scores.deinit();
    const vis = try r.device.buffer(8 * 4, mtl.ResourceOptions.shared);
    defer vis.deinit();
    const scratch = try r.device.buffer(max * 4 + 16, mtl.ResourceOptions.shared);
    defer scratch.deinit();
    const want = try r.device.buffer(8 * 512 * 4, mtl.ResourceOptions.shared);
    defer want.deinit();
    const got = try r.device.buffer(8 * 512 * 4, mtl.ResourceOptions.shared);
    defer got.deinit();
    var rng = std.Random.DefaultPrng.init(777);
    const random = rng.random();
    const Pattern = enum { finite, ties, nan, zeros, masked, partial, boundary };
    for (std.enums.values(Pattern)) |pattern| {
        for (scores.slice(u32, 8 * max), 0..) |*x, i| {
            x.* = switch (pattern) {
                .finite => @bitCast(random.float(f32) * 2 - 1),
                .ties => if (i % 79 == 0) 0x40000000 else 0x3f800000,
                .nan => if (i % 3 == 0) 0xff800000 else 0x7fc00001,
                .zeros => if (i % 2 == 0) 0x80000000 else 0,
                .masked => 0xff800000,
                .partial => random.int(u32),
                // Every 16K: 256 positive, 512 signed zeros, the rest masked.
                // Cut through the zeros in the compact list, with ties across chunks.
                .boundary => if (i % 64 == 0) 0x3f800000 else if (i % 32 == 1) (if (i % 64 == 1) 0x80000000 else 0) else 0xff800000,
            };
        }
        for ([_]u32{ 16384, 32768, 65536, 73727, 131072, 262144 }) |width| {
            const counts = vis.slice(i32, 8);
            const n: i32 = @intCast(width);
            if (pattern == .boundary) {
                @memset(counts, 16384);
            } else if (pattern == .partial) {
                counts[0..8].* = .{ -1, 0, 511, 512, 513, 8191, n - 1, n + 3 };
            } else @memset(counts, n);
            for (1..9) |nr| {
                const rows: u32 = @intCast(nr);
                const size = nr * (width / 4096) * 2048;
                const guard = scratch.contents()[size..][0..16];
                @memset(guard, 0xab);
                @memset(got.contents()[0 .. nr * 512 * 4], 0x55);
                const pass = fixture.Pass.begin(r.queue);
                g.topk512(r.p.topk512, pass.e, .{ .buf = scores }, .{ .buf = vis }, .{ .buf = want }, rows, width);
                r.p.topk512_split.encode(r.p.topk512, pass.e, .{ .buf = scores }, .{ .buf = vis }, .{ .buf = got }, .{ .buf = scratch }, rows, width);
                try pass.finish();
                try std.testing.expectEqualSlices(i32, want.slice(i32, nr * 512), got.slice(i32, nr * 512));
                for (guard) |v| try std.testing.expectEqual(@as(u8, 0xab), v);
            }
        }
    }
}
