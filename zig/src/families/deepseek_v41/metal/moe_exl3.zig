//! DeepSeek-V4.1 EXL3 MoE: fast Metal 3.2 indirect MoE + epilogues + gate_fast, or exact TwoSum fallback.
const mtl = @import("metal");
const ctx_ = @import("ctx.zig");
const weights = @import("weights.zig");
const pipelines = @import("pipelines.zig");
const moe = @import("moe.zig");

const Ctx = ctx_.Ctx;
const g = pipelines.glue;
const ex = pipelines.experts;
const f = pipelines.fused;
const lane = pipelines.exl3;
const gf = pipelines.gate_fast;
const cv = ctx_.cv;

/// moe.zig's `encodeWith` on the trellises: each expert reads act_quant(x), as the shared FP8 expert does.
pub fn encode(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, m: *const weights.X3, sh: moe.Shape, j: moe.Join, fin: ?f.Mix) !void {
    const c = x.c;
    const s = x.s;
    const R = x.rows;
    const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
    const rt: g.Route = .{ .logits = s.logits, .bias = w.gate_b, .bias_vl = w.gate_bvl orelse w.gate_b, .image = s.image, .picks = s.picks, .weights = s.wts };

    if (p.fast) |*fp| {
        if (lane.canFastExperts(m.experts, c.hidden, c.expert_width, sh.topk, R)) {
            // The row kernels can hide the router and mix sums. The wider
            // register tiles run faster alongside route selection instead.
            const early = w.fp8_dense and R <= 4;
            gf.encodeNoBarrier(&x.p.gate_fast, e, cv(gf.Ref, s.hn2), cv(gf.Ref, w.gate_w), cv(gf.Ref, s.logits), .{
                .rows = R,
                .k = c.hidden,
                .n = sh.experts,
                .x_stride = c.hidden,
                .bf16_w = 1,
            });
            if (early) try moe.sharedUp(x, e, w, s.hq2);
            e.barrier();
            if (w.fp8_dense) {
                if (early) swigluFp8(x, e) else try moe.sharedUp(x, e, w, s.hq2);
            } else if (m.shared_gu_desc == null or !try lane.gateUpBatched(p, e, m.shared_gu_desc.?, m.m.shared[0], m.m.shared[2], s.hq2, s.sact, s.sactq, R, c.swiglu_limit, s.x3)) {
                try lane.gateUp(p, e, m.m.shared[0], m.m.shared[2], s.hq2, s.sact, s.sactq, R, c.swiglu_limit, s.x3);
            }
            if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
            g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
            e.barrier();
            if (w.fp8_dense and !early) {
                swigluFp8(x, e);
                e.barrier();
            }
            // EXL3 shared down reuses x3 scratch, so finish it before reserving
            // the plan. FP8 shared down is independent and can run beside it.
            if (!w.fp8_dense) try x.x3Proj(e, m.m.shared[1], s.sactq, s.sout, false);
            ex.use(e, w.backing());
            const routes = try lane.prepareRoutes(fp, e, m.experts, s.picks, s.x3, R, c.hidden, c.expert_width, sh.topk);
            if (w.fp8_dense) try x.proj(e, s.sactq, w.shared[1], s.sout, false);
            try lane.expertsPrepared(fp, e, s.hq2, m.experts, s.picks, s.wts, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, true, routes);
            g.hcpost(&x.p.glue, e, s.mout, j.res, j.post, j.comb, j.out, R, c.hidden);
            return;
        }
    }

    const call: ex.Call = .{ .rows = R, .k = c.hidden, .n = c.expert_width, .experts = sh.experts, .topk = sh.topk };
    try ex.check(call);
    const route: ex.Route = .{ .ids = cv(ex.Ref, s.picks), .weights = cv(ex.Ref, s.wts), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
    try g.mv(&x.p.glue, e, s.hn2, w.gate_w, s.logits, R, c.hidden, sh.experts, true);
    if (w.fp8_dense) try sharedUpFp8(x, e, w) else try lane.gateUp(p, e, m.m.shared[0], m.m.shared[2], s.hq2, s.sact, s.sactq, R, c.swiglu_limit, s.x3);
    if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
    g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
    e.barrier();
    ex.use(e, w.backing());
    ex.plan(&x.p.experts, e, route, call);
    if (w.fp8_dense) swigluFp8(x, e);
    e.barrier();
    try lane.experts(p, e, s.hq2, m.experts, route, s.act, s.eout, s.x3, call, c.swiglu_limit);
    if (w.fp8_dense) try x.proj(e, s.sactq, w.shared[1], s.sout, false) else try x.x3Proj(e, m.m.shared[1], s.sactq, s.sout, false);
    moe.join(x, e, sh, j, call);
}

/// A mixed pack's shared expert w1 and w3 (FP8) on hq2 into sg and su.
fn sharedUpFp8(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer) !void {
    const s = x.s;
    try x.proj(e, s.hq2, w.shared[0], s.sg, false);
    try x.proj(e, s.hq2, w.shared[2], s.su, false);
}

/// SwiGLU of sg and su into sact and its act_quant sactq, the shared FP8 w2's input (after a barrier).
fn swigluFp8(x: *const Ctx, e: mtl.ComputeEncoder) void {
    const s = x.s;
    f.swiglu(&x.p.fused, e, cv(f.Ref, s.sg), cv(f.Ref, s.su), cv(f.Ref, s.sact), cv(f.Ref, s.sactq), x.rows * x.c.expert_width, x.c.swiglu_limit);
}
