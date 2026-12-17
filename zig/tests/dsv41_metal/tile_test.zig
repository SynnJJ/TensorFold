//! FP8 decode pipeline selection and byte parity on the device.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const fixture = @import("fixture.zig");
const recorder = @import("recorder.zig");

const testing = std.testing;
const tile = pkg.pipelines.fp8_tile;

/// Dispatches of one layer's encode at `rows` rows: on the tile, and on the row kernel's one-launch pipelines.
fn count(r: *fixture.Rig, rows: u32) ![2]usize {
    var rec: recorder.Recording = .{ .a = testing.allocator };
    defer rec.deinit();
    const x = r.ctx(&r.slot, 1101, rows);
    const s = r.streams();
    const pr = r.pres();
    const e = recorder.start(&rec);
    try pkg.layer.encode(&x, e, &r.layers[1], .{ .x = s[0], .pre = pr[0], .x_out = s[1], .pre_out = pr[1] });
    recorder.stop(e);
    var out: [2]usize = .{ 0, 0 };
    var pipe: ?mtl.objc.Id = null;
    for (rec.ops.items) |op| switch (op) {
        .pipe => |p| pipe = p,
        .groups, .threads => {
            out[0] += @intFromBool(pipe == r.p.tile.reg8.id);
            for (r.p.tile.p) |t| for (t) |cb| for (cb) |q| {
                out[0] += @intFromBool(pipe == q.id);
            };
            for (r.p.fp8.whole) |k| for (k) |t| for (t) |q| {
                out[1] += @intFromBool(pipe == q.id);
            };
        },
        else => {},
    };
    return out;
}

test "dsv41 metal: the tiny fixture's FP8 projections run on the row kernel below 6 rows and its wide ones on the tile from 6" {
    const r = try fixture.Rig.init(testing.allocator, testing.io, 1280, 44);
    defer r.deinit();
    // the fixture's wq_b (2048 columns) and index wq_b (4096) are wide at K 128; the rest stay on the row kernel
    try testing.expect(tile.minRows(.{ .k = 128, .n = 2048, .rows = 1 }, 1) == 6 and tile.minRows(.{ .k = 256, .n = 256, .rows = 1 }, 1) > tile.max_rows);
    for (1..tile.max_rows + 1) |rows| {
        const n = try count(r, @intCast(rows));
        try testing.expect(n[1] > 0 and (n[0] > 0) == (rows >= 6));
    }
    std.debug.print("PASS dsv41 metal FP8 kernel by rows: row kernel at 1-5 rows, the MMA tile for wide projections at 6-16\n", .{});
}

test "dsv41 metal: FP8 decode rows 1-8 match one row at a time, including batched wo_a" {
    const fp8 = pkg.pipelines.fp8;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var rp = try fp8.Pipelines.load(device);
    defer rp.deinit();
    var tp = try tile.Pipelines.load(device);
    defer tp.deinit();
    try testing.expect(tp.reg8.maxThreads() >= 1024);

    var rng = std.Random.DefaultPrng.init(777);
    const rand = rng.random();
    // Keep the release K splits, including 5, 9 and 20 simdgroups and the maximum 32.
    const n = 1024;
    for ([_]u32{ 1024, 1280, 2304, 4096, 5120, 6144, 8192 }) |k| {
        const batch: u32 = if (k == 4096) 8 else 1;
        const xs = k * 8 * 2;
        const ws = n * k;
        const ss = ws / 1024;
        const ys = n * 8 * 2;
        const x = try device.buffer(batch * xs, mtl.ResourceOptions.shared);
        defer x.deinit();
        const w = try device.buffer(batch * ws, mtl.ResourceOptions.shared);
        defer w.deinit();
        const s = try device.buffer(batch * ss, mtl.ResourceOptions.shared);
        defer s.deinit();
        const want = try device.buffer(batch * ys, mtl.ResourceOptions.shared);
        defer want.deinit();
        const got = try device.buffer(batch * ys, mtl.ResourceOptions.shared);
        defer got.deinit();
        for (x.slice(u16, batch * xs / 2)) |*v| v.* = 0x3c00 + (rand.int(u16) & 0x83ff);
        const codes = w.slice(u8, batch * ws);
        rand.bytes(codes);
        for (codes) |*v| {
            if (v.* & 127 == 127) v.* -= 1;
        }
        for (s.slice(u8, batch * ss)) |*v| v.* = 113 + rand.uintLessThan(u8, 12);
        codes[7] = 0x7f;
        codes[40 * k + 21] = 0xff;
        s.contents()[k / 32 - 1] = 250;
        s.contents()[k / 32] = 255;
        x.slice(u16, xs / 2)[7 * k + 1] = 0x7f80;

        const b: fp8.Batch = .{ .n = batch, .xs = xs, .ws = ws, .ss = ss, .ys = ys };
        const one: fp8.Call = .{ .k = k, .n = n, .rows = 1, .split = fp8.splitOf(k), .out = .bf16 };
        const ref = fixture.Pass.begin(queue);
        for (0..8) |i| try fp8.encodeWhole(&rp, ref.e, .{ .buf = x, .off = 2 * k * i }, .{ .buf = w }, .{ .buf = s }, .{ .buf = want, .off = 2 * n * i }, one, b);
        try ref.finish();
        for (1..9) |r| {
            const c: tile.Call = .{ .k = k, .n = n, .rows = @intCast(r), .out = .bf16 };
            try testing.expectEqual(r >= 5, tile.takes(c, batch));
            @memset(got.contents()[0 .. batch * ys], 0xa5);
            const pass = fixture.Pass.begin(queue);
            if (tile.takes(c, batch)) {
                try tile.encode(&tp, pass.e, .{ .buf = x }, .{ .buf = w }, .{ .buf = s }, .{ .buf = got }, c, .{ .n = batch, .xs = xs, .ws = ws, .ss = ss, .ys = ys });
            } else {
                var call = one;
                call.rows = c.rows;
                try fp8.encodeWhole(&rp, pass.e, .{ .buf = x }, .{ .buf = w }, .{ .buf = s }, .{ .buf = got }, call, b);
            }
            try pass.finish();
            for (0..batch) |i| {
                const end = i * ys + r * n * 2;
                try testing.expectEqualSlices(u8, want.contents()[i * ys .. end], got.contents()[i * ys .. end]);
                for (got.contents()[end .. (i + 1) * ys]) |v| try testing.expectEqual(@as(u8, 0xa5), v);
            }
        }
    }
}
