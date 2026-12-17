//! EXL3 Metal lane: exact TwoSum kernels, fast indirect MoE and the opt-in TensorOps prefill.
const std = @import("std");
const mtl = @import("metal");
const Config = @import("dsv41").config.Config;
const x3 = @import("exl3_proj").exl3_projection;
pub const x3_fast = @import("exl3_proj").exl3_fast;
pub const x3_to = @import("exl3_proj").exl3_tensorops;
pub const x3_to_moe = @import("exl3_proj").exl3_tensorops_moe;
const xe = @import("experts_exl3.zig");
const glue = @import("glue.zig");

const Ref = glue.Ref;
pub const Matrix = x3.Matrix;
pub const ExpertTables = xe.Tables;

/// Rows a launch takes on the exact lane: 1-256 rows bit-equal per row (32 and up use tf_exl3_matmul_prefill).
pub const max_rows = 256;
/// The vocab head and exact experts keep their 16-row scratch, which already covers every served call.
pub const head_max_rows = 16;
pub const xe_max_rows = 16;
/// Ungrouped row threshold on the fast EXL3 MoE lane (18 rows = 108 slots at topk=6).
pub const fast_max_rows: u32 = x3_fast.dispatch.ungrouped_fast_max_rows;

pub const LoadOptions = struct {
    /// Enable the pure Metal 3.2 fast MoE path (indirect bucketing + fused epilogues).
    fast_moe: bool = false,
    /// Optional `TF_EXL3_FAST_MOE128={0,1}` override; `null` uses chip-aware auto-dispatch.
    moe128: ?bool = null,
    /// TF_EXL3_ROW_SPLIT_K: K slices for the opt-in Split-K Compensated TwoSum; 0 keeps the default.
    split_k: u32 = 0,
    /// TF_EXL3_PREFILL_TENSOROPS: eligible dense and routed-MoE launches take the tensor-unit path (default off).
    prefill_tensorops: bool = false,
};

pub const Pipes = struct {
    proj: x3.Pipelines,
    gate_up: x3.gate_up.Pipelines,
    experts: xe.Pipelines,
    fast: ?x3_fast.Pipelines = null,
    wo_a_routes: ?mtl.Buffer = null,
    shared_gu_routes: ?mtl.Buffer = null,
    shared_gu_in_ids: ?mtl.Buffer = null,
    tensorops: ?x3_to.Pipelines = null,
    tensorops_moe: ?x3_to_moe.Pipelines = null,

    pub fn load(device: mtl.Device) !Pipes {
        return loadWith(device, .{});
    }

    pub fn loadWith(device: mtl.Device, opts: LoadOptions) !Pipes {
        var rows = try x3.Pipelines.loadWith(device, .{ .split_k = opts.split_k });
        errdefer rows.deinit();
        if (rows.split_k > x3.max_split_k) return error.InvalidExl3SplitK;
        // One partials buffer for the widest served shape: 32768 columns x at most max_split_k slices x 2 floats.
        if (rows.split_k > 1) {
            const widest: u32 = 32768;
            const bytes = std.math.mul(usize, rows.split_k, @as(usize, widest) * @sizeOf(f32) * 2) catch return error.InvalidExl3SplitK;
            rows.split_partials = try device.buffer(bytes, mtl.ResourceOptions.shared);
            rows.split_n = widest;
        }
        var pair = try x3.gate_up.Pipelines.load(device);
        errdefer pair.deinit();
        var ex_p = try xe.Pipelines.load(device);
        errdefer ex_p.deinit();
        var to: ?x3_to.Pipelines = if (opts.prefill_tensorops and device.tensorUnits())
            try x3_to.Pipelines.load(device)
        else
            null;
        errdefer if (to) |*tp| tp.deinit();
        var tom: ?x3_to_moe.Pipelines = if (opts.prefill_tensorops and device.tensorUnits())
            try x3_to_moe.Pipelines.load(device)
        else
            null;
        errdefer if (tom) |*tp| tp.deinit();
        const fp: ?x3_fast.Pipelines = if (opts.fast_moe)
            try x3_fast.Pipelines.loadWith(device, .{ .moe128 = opts.moe128 })
        else
            null;
        var wo_r: ?mtl.Buffer = null;
        if (fp != null) {
            const total_u32 = max_groups * (16 * 17 / 2);
            const buf = try device.buffer(total_u32 * 4, mtl.ResourceOptions.shared);
            const sl = buf.slice(u32, total_u32);
            var pos: usize = 0;
            for (1..17) |rr| {
                for (0..max_groups) |g| {
                    for (0..rr) |_| {
                        sl[pos] = @intCast(g);
                        pos += 1;
                    }
                }
            }
            wo_r = buf;
        }
        var sgu_r: ?mtl.Buffer = null;
        var sgu_i: ?mtl.Buffer = null;
        if (fp != null) {
            const total_sgu = 2 * (16 * 17 / 2);
            const rbuf = try device.buffer(total_sgu * 4, mtl.ResourceOptions.shared);
            const ibuf = try device.buffer(total_sgu * 4, mtl.ResourceOptions.shared);
            const rsl = rbuf.slice(u32, total_sgu);
            const isl = ibuf.slice(u32, total_sgu);
            var pos: usize = 0;
            for (1..17) |rr| {
                for (0..2) |g| {
                    for (0..rr) |row_i| {
                        rsl[pos] = @intCast(g);
                        isl[pos] = @intCast(row_i);
                        pos += 1;
                    }
                }
            }
            sgu_r = rbuf;
            sgu_i = ibuf;
        }
        return .{ .proj = rows, .gate_up = pair, .experts = ex_p, .fast = fp, .wo_a_routes = wo_r, .shared_gu_routes = sgu_r, .shared_gu_in_ids = sgu_i, .tensorops = to, .tensorops_moe = tom };
    }

    pub fn deinit(p: *Pipes) void {
        if (p.tensorops_moe) |*tp| tp.deinit();
        if (p.tensorops) |*tp| tp.deinit();
        if (p.shared_gu_in_ids) |b| b.deinit();
        if (p.shared_gu_routes) |b| b.deinit();
        if (p.wo_a_routes) |b| b.deinit();
        if (p.fast) |*fp| fp.deinit();
        p.proj.deinit();
        p.gate_up.deinit();
        p.experts.deinit();
    }
};

/// Maximum rows per fast ungrouped MoE chunk given `topk` (keeps main's 224-slot gate/up grouping budget).
pub fn fastMaxRows(topk: u32) u32 {
    const k = @max(topk, 1);
    const by_plan: u32 = @intCast(@min(x3_fast.moe_plan_max_rows, 224) / (2 * k));
    return @min(fast_max_rows, @max(by_plan, 1));
}

/// True when `t` and `(hidden, expert_width, topk, rows)` satisfy the fused fast MoE preconditions.
pub fn canFastExperts(t: xe.Tables, hidden: u32, expert_width: u32, topk: u32, rows: u32) bool {
    if (rows == 0 or topk == 0 or topk > 8 or rows > fastMaxRows(topk)) return false;
    if (t.count == 0 or hidden % 128 != 0 or expert_width % 128 != 0) return false;
    if (t.gate.buf.id != t.up.buf.id) return false;
    const expected_up_off = t.gate.off + @as(usize, t.count) * @sizeOf(x3.ExpertDescriptor);
    if (t.up.off != expected_up_off) return false;
    const slots = @as(usize, rows) * topk;
    const gu_sums_off = x3_fast.sumsOffset(hidden, 2 * slots) catch return false;
    return slots * expert_width * 2 <= gu_sums_off;
}

/// Each linear's K x N of an EXL3 pack: the kernels decode whole 128-value Hadamard blocks on both sides.
fn shapes(c: *const Config, out: *[11][2]usize) []const [2]usize {
    const kg = @as(usize, c.heads) / c.o_groups * c.head_dim;
    out[0..10].* = .{
        .{ c.hidden, c.q_lora },                          .{ c.hidden, c.head_dim },
        .{ c.q_lora, @as(usize, c.heads) * c.head_dim },  .{ kg, c.o_lora },
        .{ @as(usize, c.o_groups) * c.o_lora, c.hidden }, .{ c.q_lora, @as(usize, c.index_heads) * c.index_dim },
        .{ c.head_dim, c.index_dim },                     .{ c.hidden, c.expert_width },
        .{ c.expert_width, c.hidden },                    .{ c.hidden, c.vocab },
    };
    if (c.engram_layers.len == 0) return out[0..10];
    out[10] = .{ @as(usize, c.hashCols()) * c.engram_head_dim, (@as(usize, c.hc_mult) + 1) * c.hidden };
    return out[0..11];
}

/// A config whose linears an EXL3 pack cannot hold on this lane is refused before any kernel is built.
pub fn check(c: *const Config) !void {
    if (c.format != .exl3) return;
    if (c.o_groups > max_groups) return error.UnsupportedShape;
    var buf: [11][2]usize = undefined;
    for (shapes(c, &buf), 0..) |s, i| {
        const cap: usize = if (i == 9) head_max_rows else max_rows;
        _ = try x3.scratchBytes(s[0], s[1], cap);
    }
    _ = try x3.gate_up.scratchBytes(c.hidden, c.expert_width, max_rows);
}

/// wo_a's groups an EXL3 pack may hold (the release has 8).
pub const max_groups = 8;

/// Scratch of one launch at the widest linear; the vocab head and exact experts stay at 16 rows.
pub fn scratchBytes(c: *const Config) !usize {
    if (c.format != .exl3) return 0;
    var most: usize = 0;
    var buf: [11][2]usize = undefined;
    for (shapes(c, &buf), 0..) |s, i| {
        const cap: usize = if (i == 9) head_max_rows else max_rows; // shapes() tenth entry is the vocab head
        most = @max(most, try x3.scratchBytes(s[0], s[1], cap));
    }
    const gu = try x3.gate_up.scratchBytes(c.hidden, c.expert_width, max_rows);
    const call: xe.Call = .{
        .rows = xe_max_rows,
        .k = c.hidden,
        .n = c.expert_width,
        .experts = c.experts,
        .topk = c.topk,
    };
    const fast_slots: usize = @as(usize, fastMaxRows(c.topk)) * c.topk;
    const fast_moe = try x3_fast.moeScratchBytes(c.hidden, c.expert_width, fast_slots);
    return @max(@max(most, gu), @max(xe.scratchBytes(call), fast_moe));
}

pub fn view(r: Ref) x3.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn at(r: Ref, bytes: usize) Ref {
    return .{ .buf = r.buf, .off = r.off + bytes };
}

/// Rows per launch that fit the scratch: the request, capped at 256 normally and 16 for the wide vocab head.
fn chunkRows(k: usize, n: usize, rows: u32, scratch_bytes: usize) !u32 {
    const cap = @min(rows, max_rows);
    const head_cap = @min(rows, head_max_rows);
    if (try x3.scratchBytes(k, n, cap) <= scratch_bytes) return cap;
    if (try x3.scratchBytes(k, n, head_cap) <= scratch_bytes) return head_cap;
    return error.ScratchTooSmall;
}

/// Batched `wo_a` across all `groups` in ONE GPU dispatch (replaces 8 serial x3Proj launches).
pub fn woABatched(p: *const Pipes, e: mtl.ComputeEncoder, desc: x3.View, groups: u32, kg: u32, ol: u32, in: Ref, out: Ref, rows: u32, scratch: Ref) !bool {
    const fp = if (p.fast) |*f| f else return false;
    const rbuf = p.wo_a_routes orelse return false;
    if (rows == 0 or rows > 16 or groups == 0 or groups > max_groups) return false;
    const total_rows = @as(usize, groups) * rows;
    const need = try x3_fast.partialsOffset(kg, ol, total_rows);
    if (need > scratch.buf.length() -| scratch.off) return false;
    const r_off_u32: usize = max_groups * ((@as(usize, rows) - 1) * rows / 2);
    const routes_v = x3.View{ .buffer = rbuf, .offset = r_off_u32 * 4 };
    try x3_fast.encode.encodeBatched(fp, e, .{
        .descriptors = desc,
        .count = groups,
        .k = kg,
        .n = ol,
    }, view(in), view(out), view(scratch), .{
        .count = total_rows,
        .x_stride = kg,
        .y_stride = ol,
        .routes = .{ .ids = routes_v, .repeat = 1 },
    }, 1, .{ .force_moe128 = false });
    return true;
}

/// Batched shared expert gate+up (w1+w3 in ONE GPU dispatch) + fused SwiGLU + act_quant.
pub fn gateUpBatched(p: *const Pipes, e: mtl.ComputeEncoder, desc: x3.View, w1: Matrix, w3: Matrix, in: Ref, y: Ref, yq: Ref, rows: u32, limit: f32, scratch: Ref) !bool {
    const fp = if (p.fast) |*f| f else return false;
    const rbuf = p.shared_gu_routes orelse return false;
    const ibuf = p.shared_gu_in_ids orelse return false;
    if (rows == 0 or rows > 16 or w1.k != w3.k or w1.n != w3.n) return false;
    const total_rows = @as(usize, 2) * rows;
    const need = try x3_fast.partialsOffset(w1.k, w1.n, total_rows);
    if (need > scratch.buf.length() -| scratch.off) return false;
    const off_u32: usize = 2 * ((@as(usize, rows) - 1) * rows / 2);
    const routes_v = x3.View{ .buffer = rbuf, .offset = off_u32 * 4 };
    const in_ids_v = x3.View{ .buffer = ibuf, .offset = off_u32 * 4 };
    const xv = view(in);
    const yv = view(y);
    const yqv = view(yq);
    const sv = view(scratch);
    const rs: x3.Rows = .{ .count = rows, .x_stride = w1.k, .y_stride = w1.n };
    const ag = try x3.matrixArgs(w1, xv, yv, sv, rs);
    const au = try x3.matrixArgs(w3, xv, yqv, sv, rs);
    try x3_fast.encode.encodeBatched(fp, e, .{
        .descriptors = desc,
        .count = 2,
        .k = w1.k,
        .n = w1.n,
    }, xv, yv, sv, .{
        .count = total_rows,
        .x_stride = w1.k,
        .y_stride = w1.n,
        .input_ids = in_ids_v,
        .routes = .{ .ids = routes_v, .repeat = 1 },
    }, 1, .{ .no_epilogue = true, .force_moe128 = false });
    e.setPipeline(p.gate_up.swiglu);
    const s_off = try x3_fast.sumsOffset(w1.k, total_rows);
    const sums_g = x3.View{ .buffer = sv.buffer, .offset = sv.offset + s_off };
    const sums_u = x3.View{ .buffer = sv.buffer, .offset = sv.offset + s_off + @as(usize, rows) * w1.n * 4 };
    const views = [_]x3.View{ sums_g, sums_u, w1.svh, w3.svh, w1.bias orelse w1.svh, w3.bias orelse w3.svh, yv, yqv };
    for (views, 0..) |v, i| e.setBuffer(v.buffer, v.offset, i);
    e.setValue(ag, 8);
    e.setValue(au, 9);
    e.setValue(limit, 10);
    e.dispatchGroups(.{ .width = w1.n / 128, .height = rows }, .{ .width = 32 });
    e.barrier();
    return true;
}

/// x [rows][k] bf16 through `m` into y [rows][n] (bf16 or fp32); `scratch` holds one launch.
pub fn proj(p: *const Pipes, e: mtl.ComputeEncoder, m: Matrix, in: Ref, out: Ref, rows: u32, f32_out: bool, scratch: Ref) !void {
    if (rows == 0) return;
    if (p.tensorops) |*to| {
        if (try x3_to.encodeDense(to, e, m, view(in), view(out), .{ .count = rows, .x_stride = m.k, .y_stride = m.n, .output = if (f32_out) .f32 else .bf16 })) return;
    }
    const ob: usize = if (f32_out) 4 else 2;
    if (p.fast) |*fp| {
        const avail = scratch.buf.length() -| scratch.off;
        const per_row = m.k * 2 + m.n * 4 + 32;
        const max_chunk_raw: usize = if (avail > x3_fast.moe_plan_bytes + 64) (avail - x3_fast.moe_plan_bytes - 64) / per_row else 0;
        const max_chunk: u32 = @intCast(@min(@as(usize, 256), max_chunk_raw));
        if (max_chunk > 0) {
            var r: u32 = 0;
            while (r < rows) : (r += max_chunk) {
                const n = @min(max_chunk, rows - r);
                const rs: x3.Rows = .{ .count = n, .x_stride = m.k, .y_stride = m.n, .output = if (f32_out) .f32 else .bf16 };
                try x3_fast.encode.encodeDense(fp, e, m, view(at(in, r * m.k * 2)), view(at(out, r * m.n * ob)), view(scratch), rs, .{});
            }
            return;
        }
    }
    const step = try chunkRows(m.k, m.n, rows, scratch.buf.length() -| scratch.off);
    var r: u32 = 0;
    while (r < rows) : (r += step) {
        const n = @min(step, rows - r);
        const rs: x3.Rows = .{ .count = n, .x_stride = m.k, .y_stride = m.n, .output = if (f32_out) .f32 else .bf16 };
        try x3.encode(&p.proj, e, m, view(at(in, r * m.k * 2)), view(at(out, r * m.n * ob)), view(scratch), rs);
    }
}

/// The shared expert's w1 and w3 on x [rows][k], its clamped SwiGLU into y and that SwiGLU's act_quant into yq.
pub fn gateUp(p: *const Pipes, e: mtl.ComputeEncoder, w1: Matrix, w3: Matrix, in: Ref, y: Ref, yq: Ref, rows: u32, limit: f32, scratch: Ref) !void {
    if (p.tensorops) |*to| {
        if (p.tensorops_moe) |*moe| {
            const rs: x3.Rows = .{ .count = rows, .x_stride = w1.k, .y_stride = w1.n };
            if (rows >= 16 and x3_to.supports(w1, rows, rs) and x3_to.supports(w3, rows, rs)) {
                _ = try x3_to.encodeDense(to, e, w1, view(in), view(y), rs);
                _ = try x3_to.encodeDense(to, e, w3, view(in), view(yq), rs);
                x3_to_moe.encodeSwigluActq(moe, e, view(y), view(yq), view(y), view(yq), rows, @intCast(w1.n), limit);
                return;
            }
        }
    }
    if (p.fast) |*fp| {
        const avail = scratch.buf.length() -| scratch.off;
        var r: u32 = 0;
        while (r < rows) : (r += 16) {
            const n = @min(@as(u32, 16), rows - r);
            const rs: x3.Rows = .{ .count = n, .x_stride = w1.k, .y_stride = w1.n };
            const yo = r * w1.n * 2;
            const half = x3_fast.align16((try x3_fast.partialsOffset(w1.k, w1.n, n)) + x3_fast.moe_plan_bytes);
            if (half * 2 <= avail) {
                const xv = view(at(in, r * w1.k * 2));
                const yv = view(at(y, yo));
                const yqv = view(at(yq, yo));
                const sg = view(scratch);
                const su = view(at(scratch, half));
                const ag = try x3.matrixArgs(w1, xv, yv, sg, rs);
                const au = try x3.matrixArgs(w3, xv, yqv, su, rs);
                try x3_fast.encode.encodeDense(fp, e, w1, xv, yv, sg, rs, .{ .no_epilogue = true });
                try x3_fast.encode.encodeDense(fp, e, w3, xv, yqv, su, rs, .{ .no_epilogue = true });
                e.setPipeline(p.gate_up.swiglu);
                const s_off = try x3_fast.sumsOffset(w1.k, n);
                const sums_g = x3.View{ .buffer = sg.buffer, .offset = sg.offset + s_off };
                const sums_u = x3.View{ .buffer = su.buffer, .offset = su.offset + s_off };
                const views = [_]x3.View{ sums_g, sums_u, w1.svh, w3.svh, w1.bias orelse w1.svh, w3.bias orelse w3.svh, yv, yqv };
                for (views, 0..) |v, i| e.setBuffer(v.buffer, v.offset, i);
                e.setValue(ag, 8);
                e.setValue(au, 9);
                e.setValue(limit, 10);
                e.dispatchGroups(.{ .width = w1.n / 128, .height = n }, .{ .width = 32 });
                e.barrier();
                continue;
            }
            try x3.gate_up.encode(&p.proj, &p.gate_up, e, w1, w3, view(at(in, r * w1.k * 2)), view(at(y, yo)), view(at(yq, yo)), view(scratch), rs, limit);
        }
        return;
    }
    var r: u32 = 0;
    while (r < rows) : (r += 16) {
        const n = @min(@as(u32, 16), rows - r);
        const rs: x3.Rows = .{ .count = n, .x_stride = w1.k, .y_stride = w1.n };
        const yo = r * w1.n * 2;
        try x3.gate_up.encode(&p.proj, &p.gate_up, e, w1, w3, view(at(in, r * w1.k * 2)), view(at(y, yo)), view(at(yq, yo)), view(scratch), rs, limit);
    }
}

/// The exact TwoSum routed experts of up to 16 rows: gate and up with the route weight inside, then down into `out`.
pub fn experts(p: *const Pipes, e: mtl.ComputeEncoder, in: Ref, t: xe.Tables, r: xe.Route, act: Ref, out: Ref, scratch: Ref, c: xe.Call, limit: f32) !void {
    try xe.check(c, t);
    xe.up(&p.experts, e, cast(in), t, r, cast(act), cast(scratch), c, limit);
    xe.down(&p.experts, e, cast(act), t, r, cast(out), cast(scratch), c);
}

/// True when the loaded MoE tensor path can take this call; its descriptors must hold the five served widths.
pub fn canTensorOpsMoE(p: *const Pipes, t: xe.Tables, hidden: u32, expert_width: u32, topk: u32, rows: u32) bool {
    if (p.tensorops_moe == null or t.count == 0 or t.count > x3_to_moe.max_experts) return false;
    if (!x3_to_moe.descriptorsSupported(.{ .buffer = t.gate.buf, .offset = t.gate.off }, t.count)) return false;
    if (!x3_to_moe.descriptorsSupported(.{ .buffer = t.up.buf, .offset = t.up.off }, t.count)) return false;
    if (!x3_to_moe.descriptorsSupported(.{ .buffer = t.down.buf, .offset = t.down.off }, t.count)) return false;
    return x3_to_moe.supports(.{ .rows = rows, .experts = t.count, .picks = topk, .hidden = hidden, .width = expert_width, .limit = 10.0 });
}

/// Count a loaded MoE lane's call that stayed on the exact kernels.
pub fn noteMoeFallback() void {
    x3_to_moe.noteFallback();
}

/// Routed MoE through the plan and five TensorOps buckets, then the fused act_quant and combine.
pub fn expertsTensorOps(
    p: *const Pipes,
    e: mtl.ComputeEncoder,
    in: Ref,
    t: xe.Tables,
    picks: Ref,
    wts: Ref,
    shared_down: Ref,
    out: Ref,
    act: Ref,
    eout: Ref,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    limit: f32,
    has_shared: bool,
) !bool {
    const moe = if (p.tensorops_moe) |*m| m else {
        x3_to_moe.noteFallback();
        return false;
    };
    const gate_desc = x3.View{ .buffer = t.gate.buf, .offset = t.gate.off };
    const up_desc = x3.View{ .buffer = t.up.buf, .offset = t.up.off };
    const down_desc = x3.View{ .buffer = t.down.buf, .offset = t.down.off };
    return x3_to_moe.encodeMoE(moe, e, gate_desc, up_desc, down_desc, view(picks), view(wts), view(shared_down), view(in), view(act), view(eout), view(out), .{
        .rows = rows,
        .experts = t.count,
        .picks = topk,
        .hidden = hidden,
        .width = expert_width,
        .limit = limit,
        .has_shared = has_shared,
    });
}

/// Fast Metal 3.2 routed MoE (chip-aware W=8/moe128) with fused rot_swiglu_prerotate and rot_combine.
pub fn expertsFast(
    fp: *const x3_fast.Pipelines,
    e: mtl.ComputeEncoder,
    in: Ref,
    t: xe.Tables,
    picks: Ref,
    wts: Ref,
    shared_down: Ref,
    out: Ref,
    scratch: Ref,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    limit: f32,
    has_shared: bool,
) !void {
    const routes = try prepareRoutes(fp, e, t, picks, scratch, rows, hidden, expert_width, topk);
    try expertsPrepared(fp, e, in, t, picks, wts, shared_down, out, scratch, rows, hidden, expert_width, topk, limit, has_shared, routes);
}

pub const FastRoutes = struct {
    fused_ids: Ref,
    fused_sources: Ref,
    down: x3.Experts,
    down_rows: x3.Rows,
    plan: ?x3.View,
};

/// After route selection, schedule the down plan before independent FP8 work.
/// Keep the tail of scratch live until expertsPrepared consumes it.
pub fn prepareRoutes(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, t: xe.Tables, picks: Ref, scratch: Ref, rows: u32, hidden: u32, expert_width: u32, topk: u32) !FastRoutes {
    const slots: usize = @as(usize, rows) * topk;
    const gu_slots: usize = slots * 2;
    const gu_part = try x3_fast.partialsOffset(hidden, expert_width, gu_slots);
    const dn_part = try x3_fast.partialsOffset(expert_width, hidden, slots);
    const tail_off = @max(gu_part + x3_fast.moe_plan_bytes, dn_part + x3_fast.moe_plan_bytes);
    const routes_bytes = x3_fast.align16(gu_slots * 4);
    const fused_ids = at(scratch, tail_off);
    const fused_sources = at(scratch, tail_off + routes_bytes);

    const down_desc = x3.View{ .buffer = t.down.buf, .offset = t.down.off };
    const down: x3.Experts = .{
        .descriptors = down_desc,
        .count = t.count,
        .k = expert_width,
        .n = hidden,
    };
    const down_rows: x3.Rows = .{
        .count = slots,
        .x_stride = expert_width,
        .y_stride = hidden,
        .input_rows = slots,
        .output_rows = slots,
        .routes = .{ .ids = view(picks), .repeat = 1 },
    };
    // The usual down-plan offset overlaps the live gate/up sums. The
    // independent plan reserved by moeScratchBytes follows both route maps.
    const extra = view(at(scratch, tail_off + 2 * routes_bytes));
    const preplanned = try x3_fast.encode.preplanIndexed(fp, e, down, down_rows, extra);
    return .{ .fused_ids = fused_ids, .fused_sources = fused_sources, .down = down, .down_rows = down_rows, .plan = preplanned };
}

pub fn expertsPrepared(
    fp: *const x3_fast.Pipelines,
    e: mtl.ComputeEncoder,
    in: Ref,
    t: xe.Tables,
    picks: Ref,
    wts: Ref,
    shared_down: Ref,
    out: Ref,
    scratch: Ref,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    limit: f32,
    has_shared: bool,
    routes: FastRoutes,
) !void {
    const slots: usize = @as(usize, rows) * topk;
    const gu_slots: usize = slots * 2;
    x3_fast.encode.encodeGateUpRoutes(fp, e, view(picks), view(routes.fused_ids), view(routes.fused_sources), .{
        .rows = rows,
        .picks = topk,
        .experts = t.count,
    });
    const gate_desc = x3.View{ .buffer = t.gate.buf, .offset = t.gate.off };
    try x3_fast.encode.encodeIndexed(fp, e, .{
        .descriptors = gate_desc,
        .count = @as(usize, t.count) * 2,
        .k = hidden,
        .n = expert_width,
    }, view(in), view(scratch), view(scratch), .{
        .count = gu_slots,
        .x_stride = hidden,
        .y_stride = expert_width,
        .input_ids = view(routes.fused_sources),
        .input_rows = rows,
        .output_rows = gu_slots,
        .routes = .{ .ids = view(routes.fused_ids), .repeat = 1 },
    }, .{ .no_epilogue = true, .overlap_plan = true });

    const gu_sums_off = try x3_fast.sumsOffset(hidden, gu_slots);
    const gu_sums_gate = at(scratch, gu_sums_off);
    const gu_sums_up = at(gu_sums_gate, slots * expert_width * 4);
    x3_fast.encode.encodeRotSwiGLUPreRotate(
        fp,
        e,
        view(gu_sums_gate),
        view(gu_sums_up),
        view(wts),
        view(picks),
        view(routes.fused_ids),
        gate_desc,
        routes.down.descriptors,
        view(scratch),
        .{
            .rows = @intCast(slots),
            .k = expert_width,
            .weighted = 1,
            .experts = t.count,
            .gateup_experts = t.count * 2,
            .up_row_off = @intCast(slots),
            .act_quant = 1,
            .limit = limit,
        },
    );

    try x3_fast.encode.encodeIndexed(fp, e, routes.down, view(scratch), view(scratch), view(scratch), routes.down_rows, .{
        .prerotated = true,
        .no_epilogue = true,
        .preplanned = routes.plan,
    });

    const dn_sums_off = try x3_fast.sumsOffset(expert_width, slots);
    x3_fast.encode.encodeRotCombine(
        fp,
        e,
        view(at(scratch, dn_sums_off)),
        view(shared_down),
        view(picks),
        routes.down.descriptors,
        view(out),
        .{
            .rows = rows,
            .n = hidden,
            .picks = topk,
            .experts = t.count,
            .shared_stride = hidden,
            .y_stride = hidden,
            .has_shared = @intFromBool(has_shared),
        },
    );
}

fn cast(r: Ref) xe.Ref {
    return .{ .buf = r.buf, .off = r.off };
}

test "an EXL3 config's scratch holds its widest launch and the release's takes none" {
    var c: Config = .{};
    try std.testing.expectEqual(@as(usize, 0), try scratchBytes(&.{ .format = .release_fp8 }));
    try check(&c);
    try std.testing.expectEqual(@as(u32, 18), fastMaxRows(6));
    try std.testing.expectEqual(@as(u32, 14), fastMaxRows(8));
    try std.testing.expect((try scratchBytes(&c)) >= 16 * 5120 * 2 + 16 * @as(usize, c.vocab) * 4);
    try std.testing.expect((try scratchBytes(&c)) >= try x3_fast.moeScratchBytes(c.hidden, c.expert_width, 18 * 6));
    c.q_lora = 1200;
    try std.testing.expectError(error.UnsupportedExl3Shape, check(&c));
    try std.testing.expectError(error.UnsupportedExl3Shape, scratchBytes(&c));
}

test "EXL3 scratch caps the vocab head and exact experts at 16 rows" {
    const c: Config = .{};
    try std.testing.expectEqual(false, (LoadOptions{}).prefill_tensorops);
    const bytes = try scratchBytes(&c);
    try std.testing.expectEqual(@as(usize, 34_209_792), bytes);
    try std.testing.expect(bytes < 40 * 1024 * 1024);
    try std.testing.expect(bytes < try x3.scratchBytes(c.hidden, c.vocab, max_rows));
    try std.testing.expectEqual(max_rows, try chunkRows(c.hidden, c.expert_width, max_rows, bytes));
    try std.testing.expectEqual(head_max_rows, try chunkRows(c.hidden, c.vocab, max_rows, bytes));
    const one_row = try x3.scratchBytes(c.hidden, c.vocab, 1);
    try std.testing.expectEqual(@as(u32, 1), try chunkRows(c.hidden, c.vocab, 1, one_row));
    try std.testing.expectEqual(head_max_rows, try chunkRows(c.hidden, c.vocab, 32, try x3.scratchBytes(c.hidden, c.vocab, 16)));
    try std.testing.expectError(error.ScratchTooSmall, chunkRows(c.hidden, c.vocab, max_rows, 0));
}
