//! Experimental full-vocabulary rejection for one linear DSpark window at a time.
//! Each slot owns a snapshot of the actual scaled proposal inputs. The host and the
//! next GPU pass consume one set of draws from a separate ordered command buffer.
const std = @import("std");
const host = @import("dsv41");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const Args = extern struct {
    seed: u64 = 0,
    pos: u64 = 0,
    vocab: u32 = 0,
    n: u32 = 0,
    t: f32 = 1,
    qt: f32 = 1,
    ids: [16]u32 = @splat(0),
};
const Snapshot = struct { args: Args = .{}, anchor: u32 = 0 };
pub const Reject = struct {
    pipeline: mtl.Pipeline,
    q: mtl.Buffer,
    picks: mtl.Buffer,
    slots: []Snapshot,
    stride: usize,
    cb: ?mtl.CommandBuffer = null,
    used: usize = 0,
    accepted: usize = 0,
    offered: usize = 0,
    pub fn init(a: std.mem.Allocator, device: mtl.Device, slots: usize, v: usize, b: usize) !Reject {
        if (b > 15 or @sizeOf(Args) != 96) return error.BadRejectShape;
        const lib = try mtl.Library.fromSource(device, sources.dsv41.keyed ++ sources.dsv41.reject, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const pipe = try mtl.Pipeline.init(device, lib, "tf_dsv41_reject", false);
        errdefer pipe.deinit();
        const stride = std.mem.alignForward(usize, v * b * 4, 256);
        const q = try device.buffer(slots * stride, mtl.ResourceOptions.shared);
        errdefer q.deinit();
        const picks = try device.buffer(64, mtl.ResourceOptions.shared);
        errdefer picks.deinit();
        const s = try a.alloc(Snapshot, slots);
        @memset(s, .{});
        return .{ .pipeline = pipe, .q = q, .picks = picks, .slots = s, .stride = stride };
    }
    pub fn deinit(r: *Reject, a: std.mem.Allocator) void {
        if (r.cb) |cb| {
            cb.wait();
            cb.release();
        }
        r.pipeline.deinit();
        r.q.deinit();
        r.picks.deinit();
        a.free(r.slots);
        std.log.info("DSpark rejection windows {d} kept {d} of {d}", .{ r.used, r.accepted, r.offered });
    }
    pub fn save(r: *Reject, ask: anytype, actual: anytype, lg: []const f32, ids: []const u32) void {
        const s = &r.slots[ask.slot];
        s.args.n = 0;
        if (actual.sampled == 0 or actual.pad == 0 or actual.pos0 != ask.start + 1) return;
        s.* = .{ .anchor = ask.anchor, .args = .{ .seed = actual.seed, .pos = actual.pos0, .n = @intCast(ids.len), .vocab = @intCast(lg.len / ids.len), .qt = actual.t } };
        @memcpy(s.args.ids[0..ids.len], ids);
        const src = std.mem.sliceAsBytes(lg);
        @memcpy(r.q.contents()[ask.slot * r.stride ..][0..src.len], src);
    }
    pub fn queue(r: *Reject, q: mtl.Queue, group: []const host.iface.Segment, logits: mtl.Buffer, off: usize) void {
        if (group.len != 1 or r.cb != null) return;
        const g = group[0];
        const sm = g.sampling orelse return;
        const s = &r.slots[g.slot];
        const rows = g.tokens.len;
        if (g.dspark_n == 0 or g.parents != null or g.masks.len != 0 or rows < 2 or rows > 16 or sm.temperature <= 0 or sm.top_k != 0 or sm.top_p != 1 or sm.min_p != 0) return;
        var args = s.args;
        const n = @min(g.dspark_n, rows - 1);
        if (n > args.n or args.pos != g.start + 1 or args.seed != sm.seed or g.tokens[0] != s.anchor or !std.mem.eql(u32, g.tokens[1..][0..n], args.ids[0..n])) return;
        for (g.draws, 0..) |draw, i| if (draw != args.pos + i) return;
        args.n = @intCast(n);
        args.t = @floatCast(@max(sm.temperature, 1e-6));
        const cb = q.commandBuffer();
        const e = cb.compute(.concurrent);
        e.setPipeline(r.pipeline);
        e.setValue(args, 0);
        e.setBuffer(logits, off, 1);
        e.setBuffer(r.q, g.slot * r.stride, 2);
        e.setBuffer(r.picks, 0, 3);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
        e.end();
        cb.commit();
        r.cb = cb.retain();
    }
    pub fn collect(r: *Reject, g: host.iface.Segment, out: []u32) !bool {
        const cb = r.cb orelse return false;
        defer {
            cb.release();
            r.cb = null;
        }
        cb.wait();
        if (cb.failure() != null) return error.CommandBufferFailed;
        const s = &r.slots[g.slot];
        const n = @min(g.dspark_n, g.tokens.len - 1);
        const v = s.args.vocab;
        const ids = r.picks.slice(u32, g.tokens.len);
        for (ids) |id| if (id >= v) return error.InvalidResidual;
        @memcpy(out[0..ids.len], ids);
        var acc: usize = 0;
        while (acc < n and ids[acc] == g.tokens[acc + 1]) acc += 1;
        r.accepted += acc;
        r.offered += n;
        r.used += 1;
        s.args.n = 0;
        return true;
    }
};
